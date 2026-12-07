# Guia do modelTrainingWorker.js

Explica o arquivo [`src/workers/modelTrainingWorker.js`](src/workers/modelTrainingWorker.js) na ordem em que ele é executado.

Ideia central: transformar usuários e produtos em números, treinar uma rede neural com as compras e usar essa rede para dar uma nota a cada produto.

Os exemplos usam a Ana (comprou Fones e Relógio) e os Fones. Os valores estão arredondados, e as notas da rede são inventadas.

## Palavras usadas

| Palavra | O que significa |
|---|---|
| Tensor | Lista (1D) ou tabela (2D) de números; é o formato que o TensorFlow usa nas contas |
| Feature (característica) | Dado que descreve algo, como preço ou cor |
| Vetor | Lista de números que representa um produto ou usuário |
| Label (resposta certa) | O que o modelo deve aprender a prever: 1 = comprou, 0 = não comprou |
| Peso (`WEIGHTS`) | Importância que nós escolhemos para cada característica |
| Peso da rede | Número que a própria rede ajusta no treino |

## Ordem de execução

```
Ao carregar o arquivo
  1. Topo do arquivo

Pedido de treino
  2. self.onmessage
  3. trainModel
     4. makeContext
        5. normalize
     6. encodedProduct
        7. oneHotWeighted
     8. createTrainingData
        9. encodedUser
     10. configureNeuralNetAndTraining

Pedido de recomendação
  11. self.onmessage
  12. recommend
```

O recuo mostra quem chama quem. Algumas funções são chamadas mais de uma vez; aqui cada uma é explicada na primeira. Por exemplo, `normalize` também é usada por `encodedProduct`, e `encodedUser` também é usada por `recommend`.

## O que é cada posição do vetor

Todo produto e todo usuário vira um vetor de 14 números, sempre nesta ordem:

| Posição | O que é | Peso | Fones | Ana |
|---|---|---|---|---|
| 0 | Preço | 0.2 | 0.11 | 0.16 |
| 1 | Idade média dos compradores | 0.1 | 0.06 | 0.04 |
| 2 | Categoria: eletrônicos | 0.4 | 0.4 | 0.4 |
| 3 | Categoria: vestuário | 0.4 | 0 | 0 |
| 4 | Categoria: calçados | 0.4 | 0 | 0 |
| 5 | Categoria: acessórios | 0.4 | 0 | 0 |
| 6 | Cor: preto | 0.3 | 0.3 | 0.15 |
| 7 | Cor: prata | 0.3 | 0 | 0.15 |
| 8 | Cor: azul | 0.3 | 0 | 0 |
| 9 | Cor: branco | 0.3 | 0 | 0 |
| 10 | Cor: vermelho | 0.3 | 0 | 0 |
| 11 | Cor: bege | 0.3 | 0 | 0 |
| 12 | Cor: cinza | 0.3 | 0 | 0 |
| 13 | Cor: marrom | 0.3 | 0 | 0 |

Os pesos já estão aplicados nos valores. A ordem das categorias e cores vem da ordem em que aparecem no `products.json`.

## Ao carregar o arquivo

### 1. Topo do arquivo

Carrega o TensorFlow (`tf`) e cria as variáveis.

```js
_globalCtx = {}     // vai guardar a régua e os vetores dos produtos
_model = null       // vai guardar a rede treinada
WEIGHTS = { category: 0.4, color: 0.3, price: 0.2, age: 0.1 }
```

## Pedido de treino

### 2. self.onmessage

Recebe a mensagem da página, separa a ação dos dados e usa o `handlers` para achar a função.

```js
// recebe
{ action: "train:model", users: [...] }

// chama
trainModel({ users: [...] })
```

### 3. trainModel

Comanda o treino: busca o catálogo e chama as funções na ordem certa. Não retorna nada útil; preenche `_globalCtx` e `_model` e avisa a página quando termina.

```js
// recebe
{ users: [...] }    // 5 usuários

// no final
_globalCtx = { productVectors: [...], minAge: 22, ... }
_model = redeTreinada
```

### 4. makeContext

Monta a "régua": os limites e índices que todos os vetores usam.

```js
// recebe: 10 produtos e 5 usuários

// retorna (além de catalog e users, os dados originais)
{
  minAge: 22, maxAge: 30,             // menor e maior idade dos usuários
  minPrice: 39.99, maxPrice: 199.99,  // menor e maior preço do catálogo
  categoriesIndex: { eletrônicos: 0, vestuário: 1, calçados: 2, acessórios: 3 },
  colorsIndex: { preto: 0, prata: 1, azul: 2, branco: 3, ... },
  productAverageAgeNorm: { "Fones de Ouvido Sem Fio": 0.58, ... },  // idade média dos compradores, de 0 a 1
  numCategories: 4,                   // total de categorias
  numColors: 8,                       // total de cores
  dimensions: 14,                     // preço + idade + 4 categorias + 8 cores
}
```

Como a idade média dos compradores é calculada (Fones, comprados por pessoas de 25, 27 e 28 anos):

```
1. Soma as idades:      25 + 27 + 28 = 80
2. Divide pelo total:   80 / 3 = 26.67
3. Normaliza:           (26.67 - 22) / (30 - 22) = 0.58
```

Se ninguém comprou o produto, usa o meio entre a menor e a maior idade: 26.

### 5. normalize

Põe um número na escala de 0 a 1: `(valor - mínimo) / (máximo - mínimo)`.

```js
normalize(129.99, 39.99, 199.99)   // valor, mínimo, máximo
// (129.99 - 39.99) / (199.99 - 39.99) = 0.5625
```

### 6. encodedProduct

Transforma um produto em um vetor de 14 números.

```js
// recebe: os Fones (129.99, eletrônicos, preto) e a régua

// retorna (tensor)
[
  0.11,  // preço:       0.5625 x 0.2
  0.06,  // idade média: 0.58 x 0.1

  0.4,   // eletrônicos  <- categoria dos Fones: 1 x 0.4
  0,     // vestuário
  0,     // calçados
  0,     // acessórios

  0.3,   // preto        <- cor dos Fones: 1 x 0.3
  0,     // prata
  0,     // azul
  0,     // branco
  0,     // vermelho
  0,     // bege
  0,     // cinza
  0,     // marrom
]
```

### 7. oneHotWeighted

Transforma uma categoria ou cor em array, marcando a posição dela e aplicando o peso.

```js
oneHotWeighted(0, 4, 0.4)   // posição, total de opções, peso

// 1. oneHot -> [1, 0, 0, 0]
// 2. cast   -> [1, 0, 0, 0] (inteiro vira decimal)
// 3. mul    -> [0.4, 0, 0, 0]

// retorna (tensor)
[
  0.4,  // eletrônicos
  0,    // vestuário
  0,    // calçados
  0,    // acessórios
]
```

### 8. createTrainingData

Combina cada usuário que tem compras com cada produto do catálogo.

```js
// recebe: a régua, com usuários e produtos

// retorna
{
  xs,                  // perguntas: tensor [50, 28] (50 pares, 28 números cada)
  ys,                  // respostas: tensor [50, 1]  (1 = comprou, 0 = não comprou)
  inputDimension: 28,  // 14 do usuário + 14 do produto
}
```

| Par | Números 0 a 13 | Números 14 a 27 | Resposta |
|---|---|---|---|
| Ana + Fones | vetor da Ana | vetor dos Fones | 1 |
| Ana + Relógio | vetor da Ana | vetor do Relógio | 1 |
| Ana + Caixa de Som | vetor da Ana | vetor da Caixa de Som | 0 |

### 9. encodedUser

Transforma o usuário em 14 números: a média dos vetores dos produtos que ele comprou. Sem compras, usa só a idade dele e deixa o resto zerado.

```js
// recebe: a Ana (comprou Fones e Relógio) e a régua

// retorna (tensor [1, 14])
[[
  0.16,  // preço:       (0.1125 + 0.20) / 2
  0.04,  // idade média: (0.058 + 0.019) / 2

  0.4,   // eletrônicos: (0.4 + 0.4) / 2, os dois são eletrônicos
  0,     // vestuário
  0,     // calçados
  0,     // acessórios

  0.15,  // preto:       (0.3 + 0) / 2, só os Fones
  0.15,  // prata:       (0 + 0.3) / 2, só o Relógio
  0,     // azul
  0,     // branco
  0,     // vermelho
  0,     // bege
  0,     // cinza
  0,     // marrom
]]
```

Passos do cálculo:

| Passo | O que faz | Formato |
|---|---|---|
| `stack` | Empilha os vetores das 2 compras, um por linha | [2, 14] |
| `mean(0)` | Tira a média de cada coluna | [14] |
| `reshape` | Vira uma tabela de 1 linha | [1, 14] |

Outro exemplo: Rafael, 27 anos, que comprou Boné Estiloso (acessórios, 39.99, preto) e Mochila Executiva (acessórios, 159.99, cinza).

```js
[[
  0.08,                          // preço
  0.05,                          // idade média de quem comprou os produtos (não a do Rafael)
  0, 0, 0, 0.4,                  // categoria: acessórios
  0.15, 0, 0, 0, 0, 0, 0.15, 0,  // cor: metade preto, metade cinza
]]
```

### 10. configureNeuralNetAndTraining

Monta a rede, define como ela aprende, treina e devolve o modelo.

```
Montar   28 números -> 128 -> 64 -> 32 -> 1 nota
Regras   loss mede o erro, adam ajusta os pesos, accuracy mostra os acertos
Treinar  100 épocas, em grupos de até 32 exemplos
```

```js
// recebe
{ xs, ys, inputDimension: 28 }

// retorna: a rede treinada, que trainModel guarda em _model
```

Os pesos que a rede ajusta no treino são dela. Os do `WEIGHTS` são escolhidos por nós e não mudam.

Cuidado com a accuracy (proporção de acertos):

- Só 12 dos 50 exemplos são compras. Responder sempre "não comprou" já acertaria 76%.
- Ela é medida nos mesmos exemplos do treino. Um valor alto não prova que a rede acerta com dados novos.

## Pedido de recomendação

### 11. self.onmessage

```js
// recebe
{ action: "recommend", user: { name: "Ana Lima", age: 25, purchases: [...] } }

// chama
recommend(user, _globalCtx)
```

### 12. recommend

Dá uma nota a cada produto, ordena e envia para a página. Se a rede ainda não foi treinada, não faz nada.

```
1. Transforma a Ana em 14 números (encodedUser)
2. Junta a Ana com cada um dos 10 produtos (28 números por par)
3. Transforma os pares em tensor [10, 28]
4. Pede as notas à rede (predict)
5. Tira as notas do tensor (dataSync)
6. Liga cada nota ao seu produto, pela posição, e ordena da maior para a menor
7. Envia a lista para a página
```

```js
// recebe: a Ana e o _globalCtx

// envia para a página
{
  type: "recommend",
  user: { name: "Ana Lima", ... },
  recommendations: [
    { name: "Fones de Ouvido Sem Fio", price: 129.99, score: 0.95, ... },  // score = nota da rede
    { name: "Relógio Inteligente", price: 199.99, score: 0.91, ... },
    // ... mais 8 produtos
  ],
}
```

## Funções do TensorFlow usadas

| Função | O que faz |
|---|---|
| `tf.tensor1d` | Cria uma lista de números |
| `tf.tensor2d` | Cria uma tabela de números |
| `tf.zeros` | Cria um tensor só com zeros |
| `tf.oneHot` | Marca 1 na posição escolhida e 0 nas outras |
| `cast` | Muda o tipo do número |
| `mul` | Multiplica todos os valores |
| `tf.concat1d` | Junta várias listas em uma só |
| `tf.stack` | Empilha listas, formando uma tabela |
| `mean(0)` | Tira a média de cada coluna |
| `reshape` | Muda o formato, sem mudar os valores |
| `dataSync` | Transforma o tensor em array do JavaScript |
| `tf.sequential` | Cria uma rede com camadas em fila |
| `tf.layers.dense` | Cria uma camada em que cada neurônio recebe todos os números da anterior |
| `compile` | Define como a rede vai aprender |
| `fit` | Treina a rede |
| `predict` | Usa a rede treinada para dar as notas |
