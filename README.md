# Engenharia de IA Aplicada

Exercícios e projetos práticos da pós-graduação em Engenharia de IA Aplicada: redes neurais, machine learning, deep learning e LLMs.

## Estrutura

Cada disciplina tem sua pasta, dividida por módulo. Cada módulo guarda os exemplos e exercícios daquela etapa.

```
<Disciplina>/
  ModuloXX/
    <exemplo-ou-exercicio>/
```

## Conteúdo

### Fundamentos-IA-LLMs

| Módulo | Projeto | Descrição |
| ------ | ------- | --------- |
| 02 | [Categorização de alunos](Fundamentos-IA-LLMs/Modulo02/CriandoTreinandoPrimeiraRedeNeuralQueDeterminaCategoriaAlunos/exemplo-00) | Primeira rede neural com TensorFlow.js (Node). Classifica pessoas em premium, medium ou basic a partir de idade, cor favorita e localização. |
| 03 | [Recomendação de produtos (e-commerce)](Fundamentos-IA-LLMs/Modulo03/exemplo-01-ecommerce-recomendations-template) | Sistema de recomendação no navegador com TensorFlow.js: transforma usuários e produtos em vetores, treina uma rede neural em um Web Worker e ordena os produtos pela chance de compra. |

## Como rodar

Cada projeto é independente. Entre na pasta dele e rode:

```
npm install
npm start
```
