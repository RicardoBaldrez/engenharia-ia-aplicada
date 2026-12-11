// Recebe "fotos" da tela do jogo, roda o YOLO nelas e responde onde a mira deve atirar

// Este arquivo é um Web Worker: roda numa thread separada, para a conta pesada do YOLO não travar o jogo
// O jogo desenha um quadro a cada ~16 ms; uma detecção pode levar 100 ms ou mais
// Página e worker não compartilham variáveis: conversam só por mensagens (postMessage / onmessage)

// Carrega o TensorFlow.js, que fica disponível na variável global "tf"
// Atenção: "@latest" pega sempre a versão mais nova, então uma atualização pode mudar o comportamento
importScripts('https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@latest');

// Estrutura da rede (camadas). Os pesos aprendidos ficam nos .bin que esse arquivo aponta:
// group1-shard1of2.bin e group1-shard2of2.bin (fora do git, veja o README da raiz)
const MODEL_PATH = `yolov5n_web_model/model.json`;
// Nomes das 80 classes. O YOLO responde um número, e esta lista traduz: 0 → "person", 14 → "bird"
const LABELS_PATH = `yolov5n_web_model/labels.json`;
// O YOLO foi treinado com imagens de 640 × 640, então toda foto é redimensionada para esse tamanho
const INPUT_MODEL_DIMENSIONS = 640;

// Lista de nomes das classes, preenchida no carregamento. Ex.: _labels[14] → "bird"
let _labels = [];
// O modelo carregado. Enquanto for null, o worker ainda não está pronto e ignora os pedidos
let _model = null;

// Prepara tudo para o worker poder detectar objetos. Roda uma vez, quando o worker nasce
async function loadModelAndLabels() {
  // Espera o TensorFlow preparar onde vai fazer as contas (normalmente a GPU, via WebGL)
  await tf.ready();

  // Dois awaits: 1) baixa o arquivo, 2) converte o texto em array → ["person", "bicycle", ...]
  _labels = await (await fetch(LABELS_PATH)).json();
  // Baixa o model.json e os .bin e monta o modelo na memória
  // "Graph" model: modelo convertido do Python, pronto só para usar (não dá para treinar)
  _model = await tf.loadGraphModel(MODEL_PATH);

  // Aquecimento: a 1ª execução na GPU é lenta (compila os programas da GPU e reserva memória)
  // Rodamos uma vez com uma imagem falsa agora, para o jogo não sentir essa lentidão depois
  // shape do modelo = [1, 640, 640, 3] → 1 imagem, 640 de altura, 640 de largura, 3 cores (RGB)
  // tf.ones cria essa imagem com todos os valores = 1 (uma imagem branca); o conteúdo não importa
  const dummyInput = tf.ones(_model.inputs[0].shape);

  // executeAsync (e não predict) porque o YOLO tem etapas internas assíncronas (a filtragem das caixas)
  const warmupOutput = await _model.executeAsync(dummyInput);
  // Tensores não são limpos sozinhos: ocupam memória da GPU até chamarmos dispose
  // A imagem falsa tem 1 × 640 × 640 × 3 = 1.228.800 números, então vale liberar
  tf.dispose([dummyInput, warmupOutput]);

  // Avisa a página que o modelo está pronto
  // Só chega aqui se tudo deu certo: se algum download falhar, a função para antes desta linha
  // (hoje o main.js ainda não usa esse aviso, só trata 'prediction')
  postMessage({ type: 'model-loaded' });
}

// Transforma a foto da tela no formato que o YOLO aceita
// Ex. com uma janela de 1440 × 800:
//   foto → [800, 1440, 3] (0–255) → [640, 640, 3] → valores de 0 a 1 → [1, 640, 640, 3]
function preprocessImage(input) {
  // tf.tidy é um faxineiro: descarta os tensores intermediários criados aqui dentro
  // e mantém só o que é devolvido no return. Sem ele, a memória da GPU enche (isso roda 5× por segundo)
  return tf.tidy(() => {
    // Lê os pixels e vira números: [altura, largura, 3], cada cor de 0 a 255
    // Ex.: um pixel do céu azul → [60, 188, 252]. O canal de transparência é descartado
    const image = tf.browser.fromPixels(input);

    return tf.image
      // Redimensiona para 640 × 640 fazendo a média dos pixels vizinhos (fica suave, sem serrilhado)
      // A tela é retangular e o destino é quadrado, então a imagem fica achatada na horizontal
      .resizeBilinear(image, [INPUT_MODEL_DIMENSIONS, INPUT_MODEL_DIMENSIONS])
      // Normaliza de 0–255 para 0–1, como o YOLO foi treinado. Ex.: [60, 188, 252] → [0.24, 0.74, 0.99]
      .div(255)
      // Adiciona a dimensão do "lote" (quantas imagens): [640, 640, 3] → [1, 640, 640, 3]
      .expandDims(0);
  });
}

// Roda o YOLO na imagem já preparada e devolve as detecções como arrays comuns do JavaScript
async function runInference(tensor) {
  // A parte pesada: a imagem passa por todas as camadas do YOLO
  // A saída é uma lista de 4 tensores: [caixas, confianças, classes, quantidade de detecções válidas]
  const output = await _model.executeAsync(tensor);
  // A imagem de entrada já foi usada: libera a memória (~4,9 MB por foto)
  tf.dispose(tensor);

  // Pega só as 3 primeiras saídas. As listas andam alinhadas pela posição:
  // detecção 0 → boxes[0..3], scores[0], classes[0]
  const [boxes, scores, classes] = output.slice(0, 3);
  // .data() copia os números da GPU para arrays comuns (Float32Array), que o JS consegue ler
  // Promise.all pede as 3 cópias ao mesmo tempo, em vez de uma depois da outra
  const [boxesData, scoresData, classesData] = await Promise.all([
    boxes.data(),
    scores.data(),
    classes.data(),
  ]);

  // Os números já foram copiados, então os tensores da GPU podem ser descartados (inclusive o 4º)
  output.forEach((t) => t.dispose());

  // Ex. de retorno, com 2 patos encontrados (as vagas que sobram vêm zeradas):
  //   boxes:   [0.41, 0.22, 0.47, 0.30,  0.70, 0.15, 0.75, 0.21,  0, 0, 0, 0, ...]  → 4 números por caixa
  //   scores:  [0.83, 0.61, 0, ...]                                                  → confiança de 0 a 1
  //   classes: [14, 14, 0, ...]                                                      → 14 = "bird"
  // A caixa da detecção i fica em boxes[i * 4] até boxes[i * 4 + 3]
  return {
    boxes: boxesData,
    scores: scoresData,
    classes: classesData,
  };
}

// Começa a carregar o modelo assim que o worker nasce
// Sem await: o worker já fica escutando mensagens enquanto o modelo carrega em segundo plano
loadModelAndLabels();

// Chamado a cada mensagem da página. O main.js manda uma foto da tela a cada 200 ms:
//   data = { type: 'predict', image: ImageBitmap }
self.onmessage = async ({ data }) => {
  // Ignora mensagens que não são pedido de detecção
  if (data.type !== 'predict') return;
  // Ignora as fotos que chegam enquanto o modelo ainda carrega (_model ainda é null)
  // Não vale guardar para depois: a foto fica velha, os patos já se mexeram
  if (!_model) return;

  // Foto da tela → tensor [1, 640, 640, 3] com valores de 0 a 1
  const input = preprocessImage(data.image);
  // Tamanho real da tela (ex.: 1440 × 800). O YOLO responde em proporções de 0 a 1,
  // então isto servirá para converter de volta para pixels. Ex.: x = 0.41 × 1440 ≈ 590 px
  // (ainda não usado)
  const { width, height } = data.image;

  // Roda o YOLO: { boxes, scores, classes } (ainda não usado)
  const inferenceResults = await runInference(input);
  // Ponto de parada para estudo: com o DevTools aberto, pausa aqui para ver inferenceResults
  // Com o DevTools fechado, é ignorado. Remover quando o código estiver pronto
  debugger;

  // Responde à página onde atirar. Por enquanto os valores são fixos, de teste:
  // a mira fica parada em (400, 400). Próximo passo: usar a detecção com maior confiança
  // de classe "bird", achar o centro da caixa e converter para a tela com width e height
  postMessage({
    type: 'prediction',
    x: 400,
    y: 400,
    score: 0,
  });
};

// Aparece assim que o worker é criado, ANTES de o modelo terminar de carregar
// Significa "o worker está de pé"; quem avisa que a IA está pronta é o 'model-loaded'
console.log('🧠 YOLOv5n Web Worker initialized');
