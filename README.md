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
| 04 | [Vencendo qualquer jogo](Fundamentos-IA-LLMs/Modulo04/vencendo-qualquer-jogo) | Em andamento. IA que joga tiro aos patos sozinha: o YOLOv5n roda num Web Worker com TensorFlow.js, detecta os patos na imagem do jogo (webpack + PixiJS) e a mira segue o centro de cada um. Os pesos `.bin` são baixados à parte, veja abaixo. |
| 05 | [Web AI](Fundamentos-IA-LLMs/Modulo05/web-ai) | Em andamento. Chat com o Gemini Nano, modelo que roda dentro do próprio Chrome (Prompt API): a pergunta é digitada num campo de texto, a sessão é reaproveitada entre as perguntas (mantém o histórico), recebe a resposta aos poucos (streaming) e mostra o markdown convertido para HTML. |
| 05 | [Web AI com temperature e top K](Fundamentos-IA-LLMs/Modulo05/web-ai-temperature-topk) | Em andamento. Versão mais completa do chat com o Gemini Nano: interface própria, controles de temperature e top K, botão para parar a resposta no meio e verificação de requisitos (Chrome, flag e download do modelo). |
| 08 | [Playwright MCP](Fundamentos-IA-LLMs/Modulo08/playwright-mcp) | Em andamento. Testes end-to-end com Playwright (só Chromium) de uma aplicação web publicada, com os prompts para gerar testes pelo Playwright MCP e workflow no GitHub Actions. |
| 08 | [Login com GitHub (Context7 MCP)](Fundamentos-IA-LLMs/Modulo08/context7-mcp/nextjs-better-auth-github) | Em andamento. Demo em Next.js com login pelo GitHub usando Better Auth e SQLite local (better-sqlite3), gerado a partir de um [prompt](Fundamentos-IA-LLMs/Modulo08/context7-mcp/prompt.md) que consulta a documentação atual pelo Context7 MCP. |
| 08 | [Grafana MCP](Fundamentos-IA-LLMs/Modulo08/grafana-mcp) | Em andamento. API Fastify com OpenTelemetry que simula um vazamento de conexões no PostgreSQL, com infra de observabilidade em Docker (Prometheus, Loki, Tempo, OTel Collector e Grafana) e [prompts](Fundamentos-IA-LLMs/Modulo08/grafana-mcp/docs/grafana-mcp-prompts.md) para investigar o problema pelo Grafana MCP. |
| 09 | [Testes com Ollama](Fundamentos-IA-LLMs/Modulo09/ollama) | Em andamento. Requisições com `curl` a LLMs rodando localmente no Ollama, comparando a resposta do `llama2-uncensored:7b` (API compatível com a da OpenAI) com a do `gpt-oss:20b` (API nativa, com o raciocínio do modelo). |
| 09 | [Testes com OpenRouter](Fundamentos-IA-LLMs/Modulo09/openrouter) | Em andamento. Requisição com `curl` ao endpoint único do OpenRouter, compatível com a API da OpenAI, em que o modelo é trocado pela variável `NLP_MODEL`. |

## Como rodar

Cada projeto é independente. Entre na pasta dele e rode:

```
npm install
npm start
```

### Web AI (Módulo 05)

Não tem `npm`. Precisa do Chrome com a Prompt API (Gemini Nano) habilitada em `chrome://flags/#prompt-api-for-gemini-nano`. Sirva a pasta em `localhost` e abra a página no Chrome:

```
cd Fundamentos-IA-LLMs/Modulo05/web-ai
npx http-server
```

A versão com temperature e top K tem `package.json`. No Chrome mais novo, `LanguageModel.params()`, `temperature` e `topK` não existem mais em páginas web; nesse caso a página esconde os controles e usa o padrão do modelo:

```
cd Fundamentos-IA-LLMs/Modulo05/web-ai-temperature-topk
npm install
npm start
```

### Playwright MCP (Módulo 08)

Os testes rodam contra a [aplicação publicada](https://erickwendel.github.io/vanilla-js-web-app-example/), então precisam de internet:

```
cd Fundamentos-IA-LLMs/Modulo08/playwright-mcp
npm ci
npx playwright install --with-deps chromium
npm test
```

### Login com GitHub (Módulo 08)

Precisa de um OAuth App no GitHub com o callback `http://localhost:3000/api/auth/callback/github`. Copie `.env.example` para `.env` (ou `.env.local`) e preencha `GITHUB_CLIENT_ID`, `GITHUB_CLIENT_SECRET` e `BETTER_AUTH_SECRET`:

```
cd Fundamentos-IA-LLMs/Modulo08/context7-mcp/nextjs-better-auth-github
npm install
npx @better-auth/cli migrate
npm run dev
```

### Grafana MCP (Módulo 08)

Precisa de Docker com Docker Compose. Sobe a infra de observabilidade (Grafana em `http://localhost:3000`) e depois a API (porta 9000):

```
cd Fundamentos-IA-LLMs/Modulo08/grafana-mcp
npm run docker:infra:up
cd _alumnus && npm ci && cd ..
npm run serve
```

### Testes com Ollama (Módulo 09)

Precisa do [Ollama](https://ollama.com) instalado e do `jq`. O [request.sh](Fundamentos-IA-LLMs/Modulo09/ollama/request.sh) reúne os comandos da aula com exemplos de resposta em comentários; rode um de cada vez. Os modelos têm cerca de 3,8 GB (`llama2-uncensored:7b`) e 14 GB (`gpt-oss:20b`):

```
ollama pull llama2-uncensored:7b
ollama pull gpt-oss:20b
```

### Testes com OpenRouter (Módulo 09)

Precisa do `curl`, do `jq` e de uma chave do [OpenRouter](https://openrouter.ai). Copie `.env.example` para `.env`, preencha `OPENROUTER_API_KEY` e rode de dentro da pasta:

```
cd Fundamentos-IA-LLMs/Modulo09/openrouter
cp .env.example .env
bash request.sh
```

O modelo usado na aula (`google/gemma-3-27b-it:free`) não aparece mais na lista do OpenRouter; para executar, troque `NLP_MODEL` por um modelo disponível.

### Pesos do YOLOv5n (Módulo 04)

Os pesos do modelo (`*.bin`) ficam fora do git. Antes de rodar o Módulo 04, baixe os dois arquivos para a pasta `Fundamentos-IA-LLMs/Modulo04/vencendo-qualquer-jogo/machine-learning/yolov5n_web_model/`:

```
cd Fundamentos-IA-LLMs/Modulo04/vencendo-qualquer-jogo/machine-learning/yolov5n_web_model
curl -LO https://raw.githubusercontent.com/Hyuto/yolov5-tfjs/master/public/yolov5n_web_model/group1-shard1of2.bin
curl -LO https://raw.githubusercontent.com/Hyuto/yolov5-tfjs/master/public/yolov5n_web_model/group1-shard2of2.bin
```

Eles vêm do repositório [Hyuto/yolov5-tfjs](https://github.com/Hyuto/yolov5-tfjs), que tem o mesmo `model.json` usado aqui.
