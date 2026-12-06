import Link from "next/link";

export default function NotFound() {
  return (
    <main className="flex min-h-screen flex-col items-center justify-center gap-3 px-4 text-center">
      <h1 className="text-xl font-semibold">Page not found</h1>
      <p className="text-sm text-muted">That page does not exist, or you do not have access to it.</p>
      <Link href="/" className="btn btn-primary">Back to the dashboard</Link>
    </main>
  );
}
