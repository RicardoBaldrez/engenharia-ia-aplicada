# Demo: Next.js + Better Auth + GitHub + SQLite

Demo mínimo de login com GitHub usando [Better Auth](https://www.better-auth.com), Next.js (App Router), SQLite local (`better-sqlite3`) e Tailwind CSS. Projeto gerado a partir do prompt em [`prompt.md`](../prompt.md), com a documentação consultada via Context7 MCP.

## O que tem

- `/login`: botão "Entrar com GitHub" (login e cadastro no mesmo fluxo).
- `/`: "Hello World" mostrando "Logado como ..." ou "Você não está logado", com botão "Sair".
- Usuários e sessões salvos em `better-auth.sqlite` na raiz do projeto.

## Estrutura

```
lib/auth.ts                         instância do Better Auth (SQLite + GitHub)
lib/auth-client.ts                  auth client do React
app/api/auth/[...all]/route.ts      handler do Better Auth no App Router
app/page.tsx                        home
app/login/page.tsx                  página de login
components/session-status.tsx       lê a sessão no servidor
components/redirect-if-logged-in.tsx
components/github-sign-in-button.tsx
components/sign-out-button.tsx
components/github-icon.tsx
```

## Pré-requisitos

- Node.js 20 ou superior e npm.
- Um OAuth App no GitHub: <https://github.com/settings/developers> > New OAuth App
  - Homepage URL: `http://localhost:3000`
  - Authorization callback URL: `http://localhost:3000/api/auth/callback/github`

## Como rodar

1. Instale as dependências:

   ```bash
   npm install
   ```

2. Crie o `.env` a partir do exemplo e preencha:

   ```bash
   cp .env.example .env
   ```

   | Variável               | Valor                      |
   | ---------------------- | -------------------------- |
   | `BETTER_AUTH_SECRET`   | `openssl rand -base64 32`  |
   | `BETTER_AUTH_URL`      | `http://localhost:3000`    |
   | `GITHUB_CLIENT_ID`     | Client ID do OAuth App     |
   | `GITHUB_CLIENT_SECRET` | Client secret do OAuth App |

3. Crie as tabelas no SQLite:

   ```bash
   npx @better-auth/cli migrate
   ```

4. Suba o servidor:

   ```bash
   npm run dev
   ```

5. Abra <http://localhost:3000>.

## Observações

- O pacote `@better-auth/cli` aparece como deprecated no npm; a documentação atual registra o comando como `npx auth migrate`. Os dois geram as mesmas tabelas (`user`, `session`, `account`, `verification`).
- O Next.js 16 vem com Cache Components ativado, por isso a leitura da sessão (`headers()`) fica dentro de `<Suspense>`.
- `better-auth.sqlite`, `.env` e `.env.local` estão no `.gitignore`.
