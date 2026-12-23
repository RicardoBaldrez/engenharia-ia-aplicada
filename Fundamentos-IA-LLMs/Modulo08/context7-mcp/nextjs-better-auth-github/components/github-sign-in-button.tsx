"use client";

import { useState } from "react";
import { authClient } from "@/lib/auth-client";
import { GitHubIcon } from "@/components/github-icon";

export function GitHubSignInButton() {
  const [loading, setLoading] = useState(false);

  async function handleClick() {
    setLoading(true);
    await authClient.signIn.social({ provider: "github", callbackURL: "/" });
  }

  return (
    <button
      type="button"
      onClick={handleClick}
      disabled={loading}
      className="flex w-full items-center justify-center gap-3 rounded-lg bg-zinc-900 px-4 py-3 font-medium text-white transition hover:bg-zinc-700 disabled:opacity-60"
    >
      <GitHubIcon />
      {loading ? "Redirecionando..." : "Entrar com GitHub"}
    </button>
  );
}
