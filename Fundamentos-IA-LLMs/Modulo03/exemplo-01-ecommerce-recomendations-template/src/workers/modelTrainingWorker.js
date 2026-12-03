// RESUMO: prepara os dados para uma rede neural que recomenda produtos
// Pergunta que o modelo vai aprender a responder: "qual a chance deste usuário comprar este produto?"
//
// Caminho dos dados:
//   1. trainModel recebe os usuários e busca o catálogo de produtos
//   2. makeContext descobre limites de preço e idade e numera cores e categorias
//   3. encodedProduct transforma cada produto em 14 números
//   4. encodedUser transforma cada usuário em 14 números (média do que ele comprou)
//   5. createTrainingData junta usuário + produto (28 números) com a resposta certa (1 ou 0)
//   6. Ainda falta: criar a rede, treinar com esses dados e usar o resultado em recommend
//
// Palavras usadas no arquivo:
//   Feature (característica): dado que descreve algo, como preço ou cor
//   Vetor: lista de números que representa um produto ou usuário
//   Label (resposta certa): o que o modelo deve aprender a prever
//   Peso (WEIGHTS): importância que nós escolhemos para cada característica
//     Não confundir com os pesos da rede neural, que ela ajusta sozinha no treino

// Este arquivo é um Web Worker: roda em segundo plano, sem travar a tela durante o treino
// Carrega o TensorFlow.js, que fica disponível na variável global "tf"
// Tensor = lista (1D) ou tabela (2D) de números; é o formato que o TensorFlow usa nas contas
import "https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js";
import { workerEvents } from "../events/constants.js";

console.log("Model training worker initialized");
// Guarda o contexto do último treino, para ser usado depois na recomendação
let _globalCtx = {};

// Importância de cada característica: quanto maior o peso, mais ela influencia
// Aqui a categoria é a que mais conta e a idade é a que menos conta
// Por que pesos? Depois da normalização tudo vai de 0 a 1 e teria a mesma importância
// Multiplicar pelo peso muda isso: preço normalizado 0.56 * 0.2 = 0.11
// O peso não é criado no vetor final: cada número já entra nele multiplicado
const WEIGHTS = {
  category: 0.4,
  color: 0.3,
  price: 0.2,
  age: 0.1,
};

// Normaliza valores contínuos (preço, idade) para o intervalo de 0 a 1
// Por quê? Mantém todas as features equilibradas, para que nenhuma domine o treinamento
// Fórmula: (valor - mínimo) / (máximo - mínimo)
// Exemplo: preço = 129.99, preçoMínimo = 39.99, preçoMáximo = 199.99 -> 0.56
const normalize = (value, min, max) => (value - min) / (max - min || 1);

// Reúne tudo o que as outras funções precisam para transformar produtos e usuários em números:
// limites de preço e idade, posição de cada cor e categoria e idade média dos compradores
function makeContext(catalog, users) {
  // Limites de idade e preço, usados na normalização
  // Exemplo: ages = [25, 27, 30, 22, 28] e prices = [129.99, 199.99, 89.99, ...]
  const ages = users.map((user) => user.age);
  const prices = catalog.map((product) => product.price);

  // Exemplo: minAge = 22, maxAge = 30, minPrice = 39.99, maxPrice = 199.99
  const minAge = Math.min(...ages);
  const maxAge = Math.max(...ages);

  const minPrice = Math.min(...prices);
  const maxPrice = Math.max(...prices);

  // Lista as cores e categorias sem repetição (o Set descarta os repetidos)
  // Exemplo: categories = ['eletrônicos', 'vestuário', 'calçados', 'acessórios']
  const colors = [...new Set(catalog.map((product) => product.color))];
  const categories = [...new Set(catalog.map((product) => product.category))];

  // Dá um número a cada cor e categoria: { preto: 0, prata: 1, ... }
  // Esse número é a posição marcada no one-hot
  const colorsIndex = Object.fromEntries(
    colors.map((color, index) => {
      return [color, index];
    }),
  );

  const categoriesIndex = Object.fromEntries(
    categories.map((category, index) => {
      return [category, index];
    }),
  );

  // Calcula a idade média dos compradores de cada produto
  // midAge = meio entre a menor e a maior idade; usada quando ninguém comprou o produto
  const midAge = (minAge + maxAge) / 2;
  const ageSums = {};
  const ageCounts = {};

  // Para cada produto comprado, soma as idades e conta os compradores
  // Exemplo (Fones, comprados por pessoas de 25, 27 e 28 anos):
  // ageSums["Fones de Ouvido Sem Fio"] = 80 e ageCounts["Fones de Ouvido Sem Fio"] = 3
  users.forEach((user) => {
    user.purchases.forEach((purchase) => {
      ageSums[purchase.name] = (ageSums[purchase.name] || 0) + user.age;
      ageCounts[purchase.name] = (ageCounts[purchase.name] || 0) + 1;
    });
  });

  // Média = soma / quantidade, depois normalizada de 0 a 1
  // Exemplo (Fones): 80 / 3 = 26.67 -> (26.67 - 22) / (30 - 22) = 0.58
  const productAverageAgeNorm = Object.fromEntries(
    catalog.map((product) => {
      const average = ageCounts[product.name]
        ? ageSums[product.name] / ageCounts[product.name]
        : midAge;

      return [product.name, normalize(average, minAge, maxAge)];
    }),
  );

  return {
    catalog,
    users,
    colorsIndex,
    categoriesIndex,
    minAge,
    maxAge,
    minPrice,
    maxPrice,
    productAverageAgeNorm,
    numCategories: categories.length,
    numColors: colors.length,
    // Tamanho do vetor de um produto: (preço + idade = 2) + categorias + cores
    // Com o catálogo atual: 2 + 4 + 8 = 14 números
    dimensions: 2 + categories.length + colors.length,
  };
}

// Transforma uma categoria ou cor em uma lista de números (one-hot) já com o peso aplicado
// Por quê? Cada opção ganha sua própria posição, então o modelo não acha que
// uma cor é "maior" ou "mais próxima" que outra, como aconteceria com preto = 0, prata = 1...
// Parâmetros: index = posição a marcar, length = total de opções, weight = importância
// Passos (categoria "eletrônicos": index = 0, length = 4, weight = 0.4):
//   1. oneHot: marca 1 na posição e 0 nas outras -> [1, 0, 0, 0]
//   2. cast:   muda de inteiro para decimal      -> [1, 0, 0, 0]
//   3. mul:    multiplica tudo pelo peso         -> [0.4, 0, 0, 0]
const oneHotWeighted = (index, length, weight) =>
  tf.oneHot(index, length).cast("float32").mul(weight);

// Transforma um produto em um vetor (lista de números), pois o modelo só entende números
// Formato: [preço, idade, ...categoria, ...cor]
// Exemplo (Fones de Ouvido: 129.99, eletrônicos, preto), já com os pesos:
//   preço     -> 0.11
//   idade     -> 0.06
//   categoria -> [0.4, 0, 0, 0]
//   cor       -> [0.3, 0, 0, 0, 0, 0, 0, 0]
//   total: 1 + 1 + 4 + 8 = 14 números
function encodedProduct(product, context) {
  // Normaliza o preço de 0 a 1 e aplica o peso
  // tf.tensor1d: cria um tensor de uma dimensão; aqui, com um único número
  const price = tf.tensor1d([
    normalize(product.price, context.minPrice, context.maxPrice) *
      WEIGHTS.price,
  ]);

  // Idade média dos compradores, com peso (?? 0.5: valor do meio se o produto não tiver média)
  const age = tf.tensor1d([
    (context.productAverageAgeNorm[product.name] ?? 0.5) * WEIGHTS.age,
  ]);

  // Categoria e cor viram one-hot com peso
  const category = oneHotWeighted(
    context.categoriesIndex[product.category],
    context.numCategories,
    WEIGHTS.category,
  );

  const color = oneHotWeighted(
    context.colorsIndex[product.color],
    context.numColors,
    WEIGHTS.color,
  );

  // tf.concat1d: junta os tensores, um após o outro, em um só
  // Exemplo: [0.11], [0.06], [0.4, 0, 0, 0] -> [0.11, 0.06, 0.4, 0, 0, 0]
  // Aqui o vetor do produto fica pronto, com todos os pesos já aplicados
  return tf.concat1d([price, age, category, color]);
}

// Transforma um usuário em um vetor: a média dos vetores dos produtos que ele comprou
// Passos (usuário com 2 compras):
//   1. stack:   empilha os vetores em uma tabela, um por linha   -> formato [2, 14]
//   2. mean(0): tira a média de cada coluna                      -> formato [14]
//   3. reshape: muda só o formato, para 1 linha e 14 colunas     -> formato [1, 14]
// Por que a média? Ela resume o gosto do usuário no mesmo formato dos produtos
// Sem compras, a função não retorna nada (undefined)
// Aqui se forma o vetor do usuário, o "perfil de gosto" dele
// Exemplo (Ana comprou Fones, preto, e Relógio, prata; os dois são eletrônicos):
//               preço  idade  categoria       cor (preto, prata, ...)
//   Fones    -> [0.11, 0.06,  0.4, 0, 0, 0,   0.3,  0,    0, 0, 0, 0, 0, 0]
//   Relógio  -> [0.20, 0.02,  0.4, 0, 0, 0,   0,    0.3,  0, 0, 0, 0, 0, 0]
//   Média    -> [0.16, 0.04,  0.4, 0, 0, 0,   0.15, 0.15, 0, 0, 0, 0, 0, 0]
// Leitura: só comprou eletrônicos (0.4, o máximo) e se divide entre preto e prata (0.15 cada)
function encodedUser(user, context) {
  if (user.purchases.length) {
    return tf.stack(
      user.purchases.map(product => encodedProduct(product, context))
    )
    .mean(0)
    .reshape([
      1,
      context.dimensions
    ])
  }
}

// Monta os exemplos de treino, combinando cada usuário com cada produto
// Cada exemplo tem uma entrada (usuário + produto) e a resposta certa (1 = comprou, 0 = não comprou)
// Por que incluir o 0? O modelo precisa ver também o que o usuário não comprou para aprender a diferença
// Exemplo: 5 usuários x 10 produtos = 50 exemplos de treino
function createTrainingData(context) {
  const inputs = []
  const labels = []

  context.users.forEach(user => {
    // dataSync: tira os números do tensor e devolve uma lista comum do JavaScript
    const userVector = encodedUser(user, context).dataSync()

    context.catalog.forEach(product => {
      const productVector = encodedProduct(product, context).dataSync()
      // Resposta certa: este usuário comprou este produto?
      const label = user.purchases.some(purchase => purchase.name === product.name) ? 1 : 0

      // Junta os dois vetores em uma entrada só: 14 + 14 = 28 números
      // Exemplo (Ana + Fones):
      //   entrada  = [0.16, 0.04, 0.4, ... (Ana), 0.11, 0.06, 0.4, ... (Fones)]
      //   resposta = 1, porque a Ana comprou os Fones
      // A rede vai comparar as duas metades e aprender que combinações levam à compra
      inputs.push([...userVector, ...productVector])
      labels.push(label)
    })
  })

  // Exemplo: xs tem formato [50, 28], xy tem formato [50, 1] e inputDimension = 28
  return {
    // xs: entradas. tf.tensor2d cria uma tabela: cada linha é um exemplo, cada coluna é um número
    // Formato: [quantidade de exemplos, 28]
    xs: tf.tensor2d(inputs),
    // xy: respostas certas. O formato [quantidade, 1] coloca uma resposta por linha
    xy: tf.tensor2d(labels, [labels.length, 1]),
    // Tamanho de cada entrada: vetor do usuário + vetor do produto
    inputDimension: context.dimensions * 2
  }
}

// Prepara os dados para o treino e avisa a tela sobre o progresso
// Por enquanto só prepara: o modelo ainda não é criado nem treinado aqui
async function trainModel({ users }) {
  console.log("Training model with users:", users);

  // postMessage: envia uma mensagem do worker para a página
  postMessage({
    type: workerEvents.progressUpdate,
    progress: { progress: 50 },
  });

  // Busca o catálogo de produtos
  const catalog = await (await fetch("/data/products.json")).json();

  // Monta o contexto e guarda o vetor de cada produto já pronto
  // meta: cópia dos dados originais do produto
  const context = makeContext(catalog, users);
  context.productVectors = catalog.map((product) => {
    // Exemplo: { name: "Fones de Ouvido Sem Fio", meta: { id: 1, ... }, vector: [0.11, 0.06, 0.4, ...] }
    return {
      name: product.name,
      meta: { ...product },
      vector: encodedProduct(product, context).dataSync(),
    };
  });

  // Salva o contexto para a recomendação
  _globalCtx = context;

  // Entradas e respostas que serão usadas no treino do modelo
  const trainingData = createTrainingData(context)

  // Valores fixos, só para exemplo (ainda não vêm de um treino real)
  // epoch: uma passada completa por todos os exemplos
  // loss: tamanho do erro do modelo (quanto menor, melhor)
  // accuracy: proporção de acertos, de 0 a 1 (quanto maior, melhor)
  postMessage({
    type: workerEvents.trainingLog,
    epoch: 1,
    loss: 1,
    accuracy: 1,
  });

  // Simula o fim do treino após 1 segundo
  setTimeout(() => {
    postMessage({
      type: workerEvents.progressUpdate,
      progress: { progress: 100 },
    });
    postMessage({ type: workerEvents.trainingComplete });
  }, 1000);
}

// Vai recomendar produtos para o usuário; por enquanto só mostra o usuário no console
function recommend(user, ctx) {
  console.log("will recommend for user:", user);
  // postMessage({
  //     type: workerEvents.recommend,
  //     user,
  //     recommendations: []
  // });
}

// Liga cada ação recebida à função que deve ser executada
const handlers = {
  [workerEvents.trainModel]: trainModel,
  [workerEvents.recommend]: (d) => recommend(d.user, _globalCtx),
};

// Recebe as mensagens da página: separa a ação do resto dos dados e chama a função certa
// Exemplo: { action: "train:model", users: [...] } -> chama trainModel({ users: [...] })
self.onmessage = (e) => {
  const { action, ...data } = e.data;
  if (handlers[action]) handlers[action](data);
};
