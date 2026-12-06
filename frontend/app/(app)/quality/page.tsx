"use client";

import { useQuery } from "@tanstack/react-query";
import { CheckCircle2, CircleDashed, XCircle } from "lucide-react";
import { ErrorNote, PageHeader } from "@/components/ui";
import { api, ApiError } from "@/lib/api";

type Metric = { key: string; label: string; value: number | null; threshold: number; direction: "min" | "max"; passed: boolean | null };
type Suite = { key: string; title: string; model: string; n: number; ran_at: string | null; dataset: string | null; status: "passed" | "failed" | "not_run"; metrics: Metric[] };
type Benchmarks = { suites: Suite[]; imaging: { gate: number; classes: { label: string; auroc: number; validated: boolean }[] } };

const STATUS = {
  passed: { label: "Meets its gate", cls: "bg-ok-soft text-ok", Icon: CheckCircle2 },
  failed: { label: "Below its gate", cls: "bg-danger-soft text-danger", Icon: XCircle },
  not_run: { label: "Not measured", cls: "bg-surface-2 text-muted", Icon: CircleDashed },
};

function fmt(m: Metric, v: number) {
  if (m.key.startsWith("latency")) return v >= 1000 ? `${(v / 1000).toFixed(1)} s` : `${Math.round(v)} ms`;
  if (m.key === "min_validated_classes") return String(v);
  return v.toFixed(3);
}

function MetricRow({ m }: { m: Metric }) {
  const ratio = m.key.startsWith("latency") || m.key === "min_validated_classes";
  // Quality scores live on a 0.5-1.0 scale so the gap to the 0.90 gate is visible.
  const pos = (v: number) => Math.max(0, Math.min(100, ((v - 0.5) / 0.5) * 100));
  return (
    <li className="text-sm">
      <div className="flex items-baseline justify-between gap-3">
        <span>{m.label}</span>
        <span className="tabular-nums">
          <span className="font-semibold">{m.value == null ? "—" : fmt(m, m.value)}</span>
          <span className="text-muted"> / gate {m.direction === "max" ? "≤" : "≥"} {fmt(m, m.threshold)}</span>
          {m.passed != null && <span className={`ml-2 text-xs font-medium ${m.passed ? "text-ok" : "text-danger"}`}>{m.passed ? "pass" : "miss"}</span>}
        </span>
      </div>
      {!ratio && m.value != null && (
        <div className="relative mt-1.5 h-2 rounded-full bg-surface-2" title={`${m.label}: ${fmt(m, m.value)} (gate ${fmt(m, m.threshold)})`}>
          <span className={`block h-2 rounded-full ${m.passed ? "bg-accent" : "bg-danger"}`} style={{ width: `${pos(m.value)}%` }} />
          <span className="absolute -top-1 h-4 w-0.5 bg-text" style={{ left: `${pos(m.threshold)}%` }} aria-hidden />
        </div>
      )}
    </li>
  );
}

export default function QualityPage() {
  const { data, error, isLoading } = useQuery({ queryKey: ["benchmarks"], queryFn: () => api.get<Benchmarks>("/analytics/benchmarks") });

  if (error instanceof ApiError && error.status === 403) {
    return (<><PageHeader title="Model quality" /><p className="text-sm text-muted">Benchmark results are available to clinical and research roles.</p></>);
  }
  const counts = { passed: 0, failed: 0, not_run: 0 };
  data?.suites.forEach((s) => (counts[s.status] += 1));

  return (
    <>
      <PageHeader title="Model quality"
        subtitle="Each model and pipeline is measured against a release gate. These are the latest measured results, not targets." />
      <ErrorNote error={error} />
      {isLoading || !data ? <div className="text-sm text-muted">Loading…</div> : (
        <div className="space-y-6">
          <p className="text-sm">
            <b>{counts.passed}</b> of {data.suites.length} benchmarks meet their gate
            {counts.failed > 0 && <>, <b>{counts.failed}</b> fall short</>}
            {counts.not_run > 0 && <>, <b>{counts.not_run}</b> not measured yet</>}.
          </p>

          <div className="grid gap-4 lg:grid-cols-2">
            {data.suites.map((s) => {
              const st = STATUS[s.status];
              return (
                <section key={s.key} className="card p-4">
                  <div className="flex items-start justify-between gap-3">
                    <div className="min-w-0">
                      <h2 className="text-sm font-semibold">{s.title}</h2>
                      <p className="text-xs text-muted">{s.model}</p>
                    </div>
                    <span className={`inline-flex shrink-0 items-center gap-1 rounded-full px-2 py-0.5 text-xs font-medium ${st.cls}`}>
                      <st.Icon className="size-3" /> {st.label}
                    </span>
                  </div>
                  <ul className="mt-4 space-y-3">{s.metrics.map((m) => <MetricRow key={m.key} m={m} />)}</ul>
                  <p className="mt-4 text-xs text-muted">
                    {s.status === "not_run" ? "No evaluation data has been run for this benchmark." : (
                      <>{s.dataset ?? `${s.n} test cases`}{s.ran_at && <> · measured {new Date(s.ran_at).toLocaleString()}</>}</>
                    )}
                  </p>
                </section>
              );
            })}
          </div>

          {data.imaging.classes.length > 0 && (
            <section className="card p-4">
              <h2 className="text-sm font-semibold">Chest X-ray: accuracy per finding (AUROC)</h2>
              <p className="mb-4 mt-0.5 text-xs text-muted">
                Findings at or above the {data.imaging.gate.toFixed(2)} gate (marked line) are shown to users as validated.
                The rest are still reported, flagged as low confidence with a prompt for radiologist review.
              </p>
              <ul className="space-y-2">
                {data.imaging.classes.map((c) => (
                  <li key={c.label} className="grid grid-cols-[minmax(0,11rem)_1fr_3rem] items-center gap-3 text-sm" title={`${c.label}: AUROC ${c.auroc.toFixed(3)}`}>
                    <span className="flex items-center gap-1.5 truncate">
                      {c.label.replace("_", " ")}
                      {c.validated && <span className="rounded bg-ok-soft px-1 text-[10px] text-ok">validated</span>}
                    </span>
                    <span className="relative h-2 rounded-full bg-surface-2">
                      <span className={`block h-2 rounded-full ${c.validated ? "bg-accent" : "bg-muted/50"}`} style={{ width: `${Math.max(0, (c.auroc - 0.5) / 0.5) * 100}%` }} />
                      <span className="absolute -top-1 h-4 w-0.5 bg-text" style={{ left: `${((data.imaging.gate - 0.5) / 0.5) * 100}%` }} aria-hidden />
                    </span>
                    <span className="text-right tabular-nums">{c.auroc.toFixed(3)}</span>
                  </li>
                ))}
              </ul>
              <p className="mt-3 text-[11px] text-muted">Bars start at 0.5, the score of random guessing.</p>
            </section>
          )}
        </div>
      )}
    </>
  );
}
