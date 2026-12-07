// Treina uma rede neural e a usa para recomendar produtos
// Explicação completa, com exemplos: GUIA-WORKER.md (na raiz deste projeto)

// Este arquivo é um Web Worker: roda em segundo plano, sem travar a tela durante o treino
// Carrega o TensorFlow.js, que fica disponível na variável global "tf"
// Tensor = lista (1D) ou tabela (2D) de números; é o formato que o TensorFlow usa nas contas
import "https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js";
import { workerEvents } from "../events/constants.js";

console.log("Model training worker initialized");
// Guarda o contexto do último treino, para ser usado depois na recomendação
let _globalCtx = {};
// Guarda o modelo treinado, usado na recomendação (null até o treino terminar)
let _model = null;

// Importância de cada característica: quanto maior o peso, mais ela influencia
// Sem os pesos, tudo teria a mesma importância, pois a normalização deixa os valores entre 0 e 1
const WEIGHTS = {
  category: 0.4,
  color: 0.3,
  price: 0.2,
  age: 0.1,
};

// Normaliza valores contínuos (preço, idade) para o intervalo de 0 a 1
// Por quê? Mantém todas as features equilibradas, para que nenhuma domine o treinamento
// Fórmula: (valor - mínimo) / (máximo - mínimo)
const normalize = (value, min, max) => (value - min) / (max - min || 1);

// Reúne tudo o que as outras funções precisam para transformar produtos e usuários em números:
// limites de preço e idade, posição de cada cor e categoria e idade média dos compradores
function makeContext(catalog, users) {
  // Limites de idade e preço, usados na normalização
  const ages = users.map((user) => user.age);
  const prices = catalog.map((product) => product.price);

  const minAge = Math.min(...ages);
  const maxAge = Math.max(...ages);

  const minPrice = Math.min(...prices);
  const maxPrice = Math.max(...prices);

  // Lista as cores e categorias sem repetição (o Set descarta os repetidos)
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
  users.forEach((user) => {
    user.purchases.forEach((purchase) => {
      ageSums[purchase.name] = (ageSums[purchase.name] || 0) + user.age;
      ageCounts[purchase.name] = (ageCounts[purchase.name] || 0) + 1;
    });
  });

  // Média = soma / quantidade, depois normalizada de 0 a 1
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
// oneHot marca 1 na posição e 0 nas outras, cast muda para decimal e mul multiplica pelo peso
const oneHotWeighted = (index, length, weight) =>
  tf.oneHot(index, length).cast("float32").mul(weight);

// Transforma um produto em um vetor (lista de números), pois o modelo só entende números
// Formato: [preço, idade, ...categoria, ...cor]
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
  return tf.concat1d([price, age, category, color]);
}

// Transforma um usuário em um vetor: a média dos vetores dos produtos que ele comprou
// Por que a média? Ela resume o gosto do usuário no mesmo formato dos produtos
// stack empilha os vetores, mean(0) tira a média de cada coluna e reshape muda só o formato
function encodedUser(user, context) {
  if (user.purchases.length) {
    return tf
      .stack(user.purchases.map((product) => encodedProduct(product, context)))
      .mean(0)
      .reshape([1, context.dimensions]);
  }

  // Usuário sem compras: não há gosto conhecido, então só a idade entra
  // tf.zeros([n]): cria um tensor com n zeros
  return tf
    .concat1d([
      tf.zeros([1]), // preço ignorado
      tf.tensor1d([
        normalize(user.age, context.minAge, context.maxAge) * WEIGHTS.age,
      ]),
      tf.zeros([context.numCategories]), // categoria ignorada
      tf.zeros([context.numColors]), // cor ignorada
    ])
    .reshape([1, context.dimensions]);
}

// Monta os exemplos de treino, combinando cada usuário com cada produto
// Cada exemplo tem uma entrada (usuário + produto) e a resposta certa (1 = comprou, 0 = não comprou)
// Por que incluir o 0? O modelo precisa ver também o que o usuário não comprou para aprender a diferença
function createTrainingData(context) {
  const inputs = [];
  const labels = [];

  // Pula usuários sem compras: sem elas, não há o que aprender sobre o gosto deles
  context.users
    .filter((user) => user.purchases.length)
    .forEach((user) => {
      // dataSync: tira os números do tensor e devolve uma lista comum do JavaScript
      const userVector = encodedUser(user, context).dataSync();

      context.catalog.forEach((product) => {
        const productVector = encodedProduct(product, context).dataSync();
        // Resposta certa: este usuário comprou este produto?
        const label = user.purchases.some(
          (purchase) => purchase.name === product.name,
        )
          ? 1
          : 0;

        // Junta os dois vetores em uma entrada só: 14 + 14 = 28 números
        inputs.push([...userVector, ...productVector]);
        labels.push(label);
      });
    });

  return {
    // xs: entradas. tf.tensor2d cria uma tabela: cada linha é um exemplo, cada coluna é um número
    // Formato: [quantidade de exemplos, 28]
    xs: tf.tensor2d(inputs),
    // ys: respostas certas. O formato [quantidade, 1] coloca uma resposta por linha
    ys: tf.tensor2d(labels, [labels.length, 1]),
    // Tamanho de cada entrada: vetor do usuário + vetor do produto
    inputDimension: context.dimensions * 2,
  };
}

// Cria a rede neural e treina com os exemplos de createTrainingData
// Os 28 números entram e passam pelas camadas: 28 -> 128 -> 64 -> 32 -> 1
// Neurônio: multiplica cada entrada por um peso, soma tudo e passa o resultado adiante
// Treinar: ajustar esses pesos aos poucos para errar menos
async function configureNeuralNetAndTraining(data) {
  // tf.sequential: rede em fila, em que a saída de uma camada é a entrada da próxima
  const model = tf.sequential();

  // Primeira camada (recebe a entrada)
  // - dense: cada neurônio recebe todos os números da camada anterior
  // - inputShape: quantidade de números de cada exemplo; aqui, 28 (usuário + produto)
  // - units: 128 neurônios (muitos "olhos" para detectar padrões)
  // - activation: 'relu' (troca negativos por 0; ajuda a aprender relações que não são uma linha reta)
  model.add(
    tf.layers.dense({
      inputShape: [data.inputDimension],
      units: 128,
      activation: "relu",
    }),
  );

  // Camada oculta 1
  // - 64 neurônios (menos que a primeira camada: começa a comprimir informação)
  // - activation: 'relu' (ainda extraindo combinações relevantes de features)
  model.add(
    tf.layers.dense({
      units: 64,
      activation: "relu",
    }),
  );

  // Camada oculta 2
  // - 32 neurônios (mais estreita de novo, destilando as informações mais importantes)
  //   Exemplo: De muitos sinais, mantém apenas os padrões mais fortes
  // - activation: 'relu'
  model.add(
    tf.layers.dense({
      units: 32,
      activation: "relu",
    }),
  );

  // Camada de saída
  // - 1 neurônio porque vamos retornar apenas uma pontuação de recomendação
  // - activation: 'sigmoid' comprime o resultado para o intervalo 0–1
  //   Exemplo: 0.9 = recomendação forte, 0.1 = recomendação fraca
  model.add(tf.layers.dense({ units: 1, activation: "sigmoid" }));

  // compile: define como a rede vai aprender
  // - optimizer adam: ajusta os pesos; 0.01 é o tamanho de cada ajuste (taxa de aprendizado)
  // - binaryCrossentropy: mede o erro em respostas de sim ou não (1 ou 0)
  // - accuracy: mostra também a proporção de acertos
  model.compile({
    optimizer: tf.train.adam(0.01),
    loss: "binaryCrossentropy",
    metrics: ["accuracy"],
  });

  // fit: treina a rede comparando o que ela prevê (a partir de xs) com a resposta certa (ys)
  // - epochs: passa 100 vezes por todos os exemplos
  // - batchSize: ajusta os pesos a cada 32 exemplos (50 exemplos = 2 ajustes por época)
  // - shuffle: embaralha os exemplos a cada época, para a ordem não influenciar
  // - onEpochEnd: roda ao fim de cada época e envia os resultados para a tela
  await model.fit(data.xs, data.ys, {
    epochs: 100,
    batchSize: 32,
    shuffle: true,
    callbacks: {
      onEpochEnd: (epoch, logs) => {
        // epoch: número da passada atual pelos exemplos (começa em 0)
        // loss: tamanho do erro do modelo (quanto menor, melhor)
        // accuracy: proporção de acertos, de 0 a 1 (quanto maior, melhor)
        postMessage({
          type: workerEvents.trainingLog,
          epoch,
          loss: logs.loss,
          accuracy: logs.acc,
        });
      },
    },
  });

  return model;
}

// Controla o processo: prepara os dados, treina a rede e avisa a tela sobre o progresso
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
    return {
      name: product.name,
      meta: { ...product },
      vector: encodedProduct(product, context).dataSync(),
    };
  });

  // Salva o contexto para a recomendação
  _globalCtx = context;

  // Entradas e respostas que serão usadas no treino do modelo
  const trainingData = createTrainingData(context);
  // await: espera o treino terminar antes de seguir
  _model = await configureNeuralNetAndTraining(trainingData);

  // Avisa a tela que o treino terminou
  postMessage({
    type: workerEvents.progressUpdate,
    progress: { progress: 100 },
  });
  postMessage({ type: workerEvents.trainingComplete });
}

// Dá uma nota a cada produto com a rede treinada e envia a lista, da maior nota para a menor
function recommend(user, ctx) {
  // Sem modelo treinado, não há como recomendar
  if (!_model) return;
  const context = _globalCtx;

  // 1. Converta o usuário fornecido no vetor de features codificadas
  //    (média das compras ou, se não houver compras, só a idade)
  //    Isso transforma as informações do usuário no mesmo formato numérico
  //    que foi usado para treinar o modelo
  const userVector = encodedUser(user, context).dataSync();

  // Em aplicações reais:
  //  Armazene todos os vetores de produtos em um banco de dados vetorial (como Postgres, Neo4j ou Pinecone)
  //  Consulta: Encontre os 200 produtos mais próximos do vetor do usuário
  //  Execute _model.predict() apenas nesses produtos

  // 2. Crie pares de entrada: para cada produto, concatene o vetor do usuário
  //    com o vetor codificado do produto.
  //    Por quê? O modelo prevê o "score de compatibilidade" para cada par (usuário, produto).
  const inputs = context.productVectors.map(({ vector }) => {
    return [...userVector, ...vector];
  });

  // 3. Converta todos esses pares (usuário, produto) em um único Tensor.
  //    Formato: [numProdutos, inputDim]; aqui, [10, 28]
  const inputTensor = tf.tensor2d(inputs);

  // 4. Rode a rede neural treinada em todos os pares (usuário, produto) de uma vez.
  //    O resultado é uma pontuação para cada produto entre 0 e 1.
  //    Quanto maior, maior a probabilidade do usuário querer aquele produto
  const predictions = _model.predict(inputTensor);

  // 5. Extraia as pontuações para um array JS normal.
  const scores = predictions.dataSync();

  // Junta cada produto com a sua pontuação
  const recommendations = context.productVectors.map((item, index) => {
    return {
      ...item.meta,
      name: item.name,
      score: scores[index], // previsão do modelo para este produto
    };
  });

  // 6. Ordene da maior pontuação para a menor
  const sortedItems = recommendations.sort((a, b) => b.score - a.score);

  // 7. Envie a lista ordenada de produtos recomendados
  //    para a thread principal (a UI pode exibi-los agora)
  postMessage({
    type: workerEvents.recommend,
    user,
    recommendations: sortedItems,
  });

  console.log("will recommend for user:", user);
}

// Liga cada ação recebida à função que deve ser executada
const handlers = {
  [workerEvents.trainModel]: trainModel,
  [workerEvents.recommend]: (d) => recommend(d.user, _globalCtx),
};

// Recebe as mensagens da página: separa a ação do resto dos dados e chama a função certa
self.onmessage = (e) => {
  const { action, ...data } = e.data;
  if (handlers[action]) handlers[action](data);
};
