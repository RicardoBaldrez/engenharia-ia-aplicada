import { Suspense } from "react";
import { GitHubSignInButton } from "@/components/github-sign-in-button";
import { RedirectIfLoggedIn } from "@/components/redirect-if-logged-in";

export default function LoginPage() {
  return (
    <main className="flex flex-1 items-center justify-center bg-zinc-50 p-6">
      <Suspense fallback={null}>
        <RedirectIfLoggedIn />
      </Suspense>
      <div className="w-full max-w-sm rounded-2xl border border-zinc-200 bg-white p-8 shadow-sm">
        <h1 className="text-2xl font-semibold text-zinc-900">Entrar</h1>
        <p className="mt-2 mb-6 text-sm text-zinc-500">
          Use sua conta do GitHub para entrar ou criar uma conta.
        </p>
        <GitHubSignInButton />
      </div>
    </main>
  );
}
