import "https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js";
import { workerEvents } from "../events/constants.js";

console.log("Model training worker initialized");
let _globalCtx = {};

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

function makeContext(catalog, users) {
  const ages = users.map((user) => user.age);
  const prices = catalog.map((product) => product.price);

  const minAge = Math.min(...ages);
  const maxAge = Math.max(...ages);

  const minPrice = Math.min(...prices);
  const maxPrice = Math.max(...prices);

  const colors = [...new Set(catalog.map((product) => product.color))];
  const categories = [...new Set(catalog.map((product) => product.category))];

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

  // Computa a média de idade dos compradores por produto
  const midAge = (minAge + maxAge) / 2;
  const ageSums = {};
  const ageCounts = {};

  users.forEach((user) => {
    user.purchases.forEach((purchase) => {
      ageSums[purchase.name] = (ageSums[purchase.name] || 0) + user.age;
      ageCounts[purchase.name] = (ageCounts[purchase.name] || 0) + 1;
    });
  });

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
    // (price + age = 2) + categories + colors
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

function encodedProduct(product, context) {
  // Normalizando os dados para serem de 0 a 1 e aplicar o peso na recomendação
  const price = tf.tensor1d([
    normalize(product.price, context.minPrice, context.maxPrice) *
      WEIGHTS.price,
  ]);

  const age = tf.tensor1d([
    (context.productAverageAgeNorm[product.name] ?? 0.5) * WEIGHTS.age,
  ]);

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

  return tf.concat1d([price, age, category, color]);
}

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

function createTrainingData(context) {
  const inputs = []
  const labels = []

  context.users.forEach(user => {
    const userVector = encodedUser(user, context).dataSync()

    context.catalog.forEach(product => {
      const productVector = encodedProduct(product, context).dataSync()
      const label = user.purchases.some(purchase => purchase.name === product.name) ? 1 : 0

      inputs.push([...userVector, ...productVector])
      labels.push(label)
    })
  })

  return {
    xs: tf.tensor2d(inputs),
    xy: tf.tensor2d(labels, [labels.length, 1]),
    inputDimension: context.dime * 2
  }
}

async function trainModel({ users }) {
  console.log("Training model with users:", users);

  postMessage({
    type: workerEvents.progressUpdate,
    progress: { progress: 50 },
  });

  const catalog = await (await fetch("/data/products.json")).json();

  const context = makeContext(catalog, users);
  context.productVectors = catalog.map((product) => {
    return {
      name: product.name,
      meta: { ...product },
      vector: encodedProduct(product, context).dataSync(),
    };
  });

  _globalCtx = context;

  const trainingData = createTrainingData(context)
  debugger
  postMessage({
    type: workerEvents.trainingLog,
    epoch: 1,
    loss: 1,
    accuracy: 1,
  });

  setTimeout(() => {
    postMessage({
      type: workerEvents.progressUpdate,
      progress: { progress: 100 },
    });
    postMessage({ type: workerEvents.trainingComplete });
  }, 1000);
}

function recommend(user, ctx) {
  console.log("will recommend for user:", user);
  // postMessage({
  //     type: workerEvents.recommend,
  //     user,
  //     recommendations: []
  // });
}

const handlers = {
  [workerEvents.trainModel]: trainModel,
  [workerEvents.recommend]: (d) => recommend(d.user, _globalCtx),
};

self.onmessage = (e) => {
  const { action, ...data } = e.data;
  if (handlers[action]) handlers[action](data);
};
