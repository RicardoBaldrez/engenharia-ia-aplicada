# Engenharia de IA Aplicada

Exercícios e projetos práticos da pós-graduação em Engenharia de IA Aplicada: redes neurais, machine learning, deep learning e LLMs.

## Estrutura

Cada disciplina tem sua pasta, dividida por módulo. Cada módulo guarda os exemplos e exercícios daquela etapa.

```
<Disciplina>/
  ModuloXX/
    <projeto>/
```

## Conteúdo

### Fundamentos-IA-LLMs

| Módulo | Projeto | Descrição |
| ------ | ------- | --------- |
| 02 | [Categorização de alunos](Fundamentos-IA-LLMs/Modulo02/categorizacao-de-alunos) | Primeira rede neural com TensorFlow.js (Node). Classifica pessoas em premium, medium ou basic a partir de idade, cor favorita e localização. |
| 03 | [Recomendação de produtos (e-commerce)](Fundamentos-IA-LLMs/Modulo03/recomendacao-de-produtos) | Sistema de recomendação no navegador com TensorFlow.js: transforma usuários e produtos em vetores, treina uma rede neural em um Web Worker e ordena os produtos pela chance de compra. |
| 04 | [Vencendo qualquer jogo](Fundamentos-IA-LLMs/Modulo04/vencendo-qualquer-jogo) | Em andamento. Base do projeto: jogo de tiro aos patos em JS (webpack + PixiJS) com o modelo de detecção de objetos YOLOv5n já incluso, para a IA aprender a jogar sozinha. |

## Como rodar

Cada projeto é independente. Entre na pasta dele e rode:

```
npm install
npm start
```
