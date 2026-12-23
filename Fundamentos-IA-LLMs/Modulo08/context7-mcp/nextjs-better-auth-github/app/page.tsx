import { Suspense } from "react";
import { SessionStatus } from "@/components/session-status";

export default function Home() {
  return (
    <main className="flex flex-1 items-center justify-center bg-zinc-50 p-6">
      <div className="w-full max-w-md rounded-2xl border border-zinc-200 bg-white p-8 text-center shadow-sm">
        <h1 className="text-3xl font-bold text-zinc-900">Hello World</h1>
        <Suspense
          fallback={<p className="mt-6 text-zinc-400">Carregando sessão...</p>}
        >
          <SessionStatus />
        </Suspense>
      </div>
    </main>
  );
}
