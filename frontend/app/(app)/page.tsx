"use client";

import { useQuery } from "@tanstack/react-query";
import { ErrorNote, PageHeader, Stat } from "@/components/ui";
import { api, ApiError } from "@/lib/api";

type Overview = {
  patients: number;
  documents: Record<string, number>;
  images: Record<string, number>;
  top_findings: { label: string; count: number }[];
  documents_daily: { day: string; count: number }[];
  chat: {
    answers_7d: number; latency_p50_ms: number | null; latency_p95_ms: number | null; ttft_p50_ms: number | null;
    validation_pass_rate: number | null; grounded_score: number | null;
  };
};

const ms = (v: number | null) => (v == null ? "—" : v >= 1000 ? `${(v / 1000).toFixed(1)} s` : `${Math.round(v)} ms`);
const pct = (v: number | null) => (v == null ? "—" : `${Math.round(v * 100)}%`);
const sum = (o: Record<string, number>) => Object.values(o).reduce((a, b) => a + b, 0);

function DailyBars({ rows }: { rows: { day: string; count: number }[] }) {
  // Fill the gaps so a day with no uploads shows as an empty slot instead of vanishing.
  const byDay = new Map(rows.map((r) => [r.day, r.count]));
  const days = Array.from({ length: 14 }, (_, i) => {
    const d = new Date();
    d.setDate(d.getDate() - (13 - i));
    const key = `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
    return { key, label: d.toLocaleDateString(undefined, { day: "numeric", month: "short" }), count: byDay.get(key) ?? 0 };
  });
  const max = Math.max(1, ...days.map((d) => d.count));
  if (days.every((d) => d.count === 0)) return <p className="text-sm text-muted">No uploads in this period.</p>;
  return (
    <div>
      <div className="flex h-28 items-end gap-0.5 border-b border-border">
        {days.map((d) => (
          <div key={d.key} className="group relative flex h-full flex-1 items-end justify-center" title={`${d.label}: ${d.count} document${d.count === 1 ? "" : "s"}`}>
            {d.count > 0 && <span className="absolute -top-1 hidden text-[11px] tabular-nums text-muted group-hover:block">{d.count}</span>}
            <span className="w-full max-w-6 rounded-t bg-accent opacity-85 group-hover:opacity-100" style={{ height: `${(d.count / max) * 88}%` }} />
          </div>
        ))}
      </div>
      <div className="mt-1 flex justify-between text-[11px] text-muted">
        <span>{days[0].label}</span><span>peak {max}/day</span><span>{days[13].label}</span>
      </div>
    </div>
  );
}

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
            <h2 className="mb-3 text-sm font-semibold">Documents uploaded per day, last 14 days</h2>
            <DailyBars rows={data.documents_daily} />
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
