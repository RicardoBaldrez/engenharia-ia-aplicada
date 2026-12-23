import Link from "next/link";
import { headers } from "next/headers";
import { auth } from "@/lib/auth";
import { SignOutButton } from "@/components/sign-out-button";

export async function SessionStatus() {
  const session = await auth.api.getSession({ headers: await headers() });

  if (!session) {
    return (
      <div className="mt-6 flex flex-col items-center gap-4">
        <p className="text-zinc-700">Você não está logado</p>
        <Link
          href="/login"
          className="rounded-lg bg-zinc-900 px-4 py-2 text-sm font-medium text-white transition hover:bg-zinc-700"
        >
          Ir para o login
        </Link>
      </div>
    );
  }

  return (
    <div className="mt-6 flex flex-col items-center gap-4">
      {session.user.image && (
        // eslint-disable-next-line @next/next/no-img-element
        <img
          src={session.user.image}
          alt={session.user.name}
          className="h-16 w-16 rounded-full"
        />
      )}
      <p className="text-zinc-700">
        Logado como{" "}
        <span className="font-semibold">
          {session.user.name || session.user.email}
        </span>
      </p>
      <p className="text-sm text-zinc-500">{session.user.email}</p>
      <SignOutButton />
    </div>
  );
}
