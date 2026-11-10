"use client";

import { useQuery } from "@tanstack/react-query";
import { ErrorNote, PageHeader, Stat } from "@/components/ui";
import { api, ApiError } from "@/lib/api";

type Overview = {
  patients: number;
  documents: Record<string, number>;
  images: Record<string, number>;
  top_findings: { label: string; count: number }[];
  chat: {
    answers_7d: number; latency_p50_ms: number | null; latency_p95_ms: number | null; ttft_p50_ms: number | null;
    validation_pass_rate: number | null; grounded_score: number | null;
  };
};

const ms = (v: number | null) => (v == null ? "—" : v >= 1000 ? `${(v / 1000).toFixed(1)} s` : `${Math.round(v)} ms`);
const pct = (v: number | null) => (v == null ? "—" : `${Math.round(v * 100)}%`);
const sum = (o: Record<string, number>) => Object.values(o).reduce((a, b) => a + b, 0);

export default function Dashboard() {
  const { data, error, isLoading } = useQuery({
    queryKey: ["overview"],
    queryFn: () => api.get<Overview>("/analytics/overview"),
    refetchInterval: 30_000,
  });

  if (error instanceof ApiError && error.status === 403) {
    return (
      <>
        <PageHeader title="Dashboard" />
        <p className="text-sm text-muted">Analytics are available to clinical and research roles. Use the AI Assistant to ask about your records.</p>
      </>
    );
  }

  const maxFinding = Math.max(1, ...(data?.top_findings ?? []).map((f) => f.count));

  return (
    <>
      <PageHeader title="Dashboard" subtitle="Platform activity and AI quality over the last 7 days" />
      <ErrorNote error={error} />
      {isLoading || !data ? (
        <div className="text-sm text-muted">Loading…</div>
      ) : (
        <div className="space-y-6">
          <section className="grid grid-cols-2 gap-3 lg:grid-cols-4">
            <Stat label="Patients" value={data.patients} />
            <Stat label="Documents indexed" value={data.documents.completed ?? 0} hint={`${sum(data.documents)} total · ${data.documents.failed ?? 0} failed`} />
            <Stat label="Images analysed" value={data.images.completed ?? 0} hint={`${sum(data.images)} total`} />
            <Stat label="AI answers" value={data.chat.answers_7d} />
          </section>

          <section>
            <h2 className="mb-2 text-sm font-semibold">Assistant performance</h2>
            <div className="grid grid-cols-2 gap-3 lg:grid-cols-5">
              <Stat label="Time to first token (p50)" value={ms(data.chat.ttft_p50_ms)} />
              <Stat label="Full answer (p50)" value={ms(data.chat.latency_p50_ms)} />
              <Stat label="Full answer (p95)" value={ms(data.chat.latency_p95_ms)} />
              <Stat label="Validation pass rate" value={pct(data.chat.validation_pass_rate)} hint="Target ≥ 90%" />
              <Stat label="Grounded score" value={pct(data.chat.grounded_score)} hint="Target ≥ 90%" />
            </div>
          </section>

          <section className="card p-4">
            <h2 className="mb-3 text-sm font-semibold">Most frequent positive imaging findings</h2>
            {data.top_findings.length === 0 ? (
              <p className="text-sm text-muted">No imaging findings yet.</p>
            ) : (
              <ul className="space-y-2">
                {data.top_findings.map((f) => (
                  <li key={f.label} className="grid grid-cols-[9rem_1fr_2.5rem] items-center gap-3 text-sm">
                    <span className="truncate">{f.label}</span>
                    <span className="h-2 rounded-full bg-surface-2">
                      <span className="block h-2 rounded-full bg-accent" style={{ width: `${(f.count / maxFinding) * 100}%` }} />
                    </span>
                    <span className="text-right tabular-nums text-muted">{f.count}</span>
                  </li>
                ))}
              </ul>
            )}
          </section>
        </div>
      )}
    </>
  );
}
