"use client";

import { useQuery } from "@tanstack/react-query";
import { Search } from "lucide-react";
import { useState } from "react";
import { ErrorNote, PageHeader } from "@/components/ui";
import { api, type Patient } from "@/lib/api";

type Hit = { chunk_id: string; document_id: string; filename: string | null; section: string | null; page: number | null; content: string; score: number };

export default function SearchPage() {
  const [draft, setDraft] = useState("");
  const [q, setQ] = useState("");
  const [patientId, setPatientId] = useState("");
  const patients = useQuery({ queryKey: ["patients", ""], queryFn: () => api.get<Patient[]>("/patients") });
  const results = useQuery({
    queryKey: ["search", q, patientId],
    queryFn: () => api.get<Hit[]>(`/search?q=${encodeURIComponent(q)}${patientId ? `&patient_id=${patientId}` : ""}`),
    enabled: q.length >= 2,
  });

  return (
    <>
      <PageHeader title="Search medical records" subtitle="Semantic and keyword search, fused and reranked" />
      <form className="mb-5 flex flex-wrap gap-2" onSubmit={(e) => { e.preventDefault(); setQ(draft.trim()); }}>
        <input className="input min-w-0 flex-1" placeholder="e.g. most recent HbA1c, metformin dose, pleural effusion" value={draft} onChange={(e) => setDraft(e.target.value)} />
        <select className="input w-auto" value={patientId} onChange={(e) => setPatientId(e.target.value)}>
          <option value="">All accessible records</option>
          {patients.data?.map((p) => <option key={p.id} value={p.id}>{p.full_name}</option>)}
        </select>
        <button className="btn btn-primary"><Search className="size-4" /> Search</button>
      </form>
      <ErrorNote error={results.error} />
      {results.isFetching && <p className="text-sm text-muted">Searching…</p>}
      <ul className="space-y-3">
        {results.data?.map((h) => (
          <li key={h.chunk_id} className="card p-4">
            <div className="mb-1 flex flex-wrap items-center gap-2 text-xs text-muted">
              <span className="font-medium text-text">{h.filename ?? "Knowledge base"}</span>
              {h.section && <span className="rounded bg-surface-2 px-1.5">{h.section}</span>}
              {h.page && <span>p. {h.page}</span>}
              <span className="ml-auto tabular-nums">relevance {h.score.toFixed(3)}</span>
            </div>
            <p className="text-sm leading-relaxed">{h.content}</p>
          </li>
        ))}
        {results.data?.length === 0 && <li className="text-sm text-muted">No matching records.</li>}
      </ul>
    </>
  );
}
