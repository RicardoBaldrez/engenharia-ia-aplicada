# Vazamento de conexões em `/students/db-leaky-connections`

Data: 2026-12-24. Serviço: `alumnus_app_9532`. Fontes: Prometheus, Loki e Tempo, consultados pelo Grafana MCP.

## Diagnóstico

O endpoint pega uma conexão do pool a cada requisição e nunca a devolve. Com `max: 2`, depois de duas requisições o pool se esgota e as seguintes falham com 500.

A origem é [main.ts:84](../_alumnus/src/scenarios/db-leaky-connections/main.ts#L84), onde o handler obtém a conexão e não chama `client.release()`. A [linha 52](../_alumnus/src/scenarios/db-leaky-connections/main.ts#L52) (`pool.connect()`) é só onde o erro estoura.

## Correlação da telemetria

| Fonte | O que mostra |
|---|---|
| Prometheus | Nos 15 minutos anteriores à consulta, cerca de 446 respostas 500 e nenhuma 200. Falhas levam em média 1002 ms; o sucesso registrado levou 23 ms |
| Loki | `timeout exceeded when trying to connect`, com stack em `main.ts:52` chamado por `main.ts:84` |
| Tempo | Spans HTTP e Fastify com status 500 e a mesma exceção. Nenhum span `pg` no trace de falha analisado |
| Loki (inicialização) | `maxConnections: 2`, `connectionTimeout: 1s` |

## Linha do tempo (UTC)

| Horário | Evento |
|---|---|
| 14:16:15 | A aplicação sobe |
| 14:16:18 e 14:16:19 | Duas requisições com sucesso |
| 14:16:22 | Começam as falhas |

## Trace com falha

Trace `41a7100b62d02d6a0cf9a25fd1b34f7f`:

```
GET (cliente)                                1003 ms  erro
└─ GET /students/db-leaky-connections        1002 ms  erro, 500
   └─ request (fastify)                      1001 ms
      └─ handler                             1001 ms  exceção: timeout exceeded
```

Os cerca de 1000 ms das falhas correspondem ao `connectionTimeoutMillis`: a requisição espera uma conexão livre que não aparece. O volume alto de erros vem do [index.ts](../_alumnus/src/index.ts#L16-L33), que em modo `production` chama o endpoint a cada 2 segundos.

## Correção proposta (não aplicada)

Adicionar apenas um `finally` com `client.release()` não basta. O `createConnection` também guarda cada conexão em `leakedConnections` ([linha 55](../_alumnus/src/scenarios/db-leaky-connections/main.ts#L55)), e o reset e o encerramento chamariam `release()` de novo na mesma conexão, o que faz o `pg` lançar erro. O handler precisa obter a conexão sem passar por essa lista:

```typescript
const client = await this.pool!.connect()
try {
  const result = await client.query('SELECT * FROM students LIMIT 1')
  return reply.send({ students: result.rows, message: 'Students retrieved successfully' })
} finally {
  client.release()
}
```

O `try/catch` externo do handler continua, para registrar o erro e responder 500.

## Ressalvas

- A falta de spans de release não prova o vazamento, porque o trace de sucesso também não os tem. A evidência é o padrão (2 sucessos e depois só timeout) junto com o código.
- O roteiro do cenário cita `main.ts:51` e `main.ts:80`; no código atual as linhas são 52 e 84.
- O Loki mostra dois sucessos, mas a métrica conta um e a busca por traces com status 200 achou um. A causa da diferença não foi investigada.
- O endpoint de reset não foi chamado e a correção não foi validada. O reset sozinho só adia o problema por mais duas requisições.
