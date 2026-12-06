"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { FileText, ImageIcon, MessageSquareText, ShieldCheck, Trash2, Upload, X } from "lucide-react";
import Link from "next/link";
import { useParams } from "next/navigation";
import { useRef, useState } from "react";
import { ErrorNote, PageHeader, StatusBadge } from "@/components/ui";
import { api, type Access, type Doc, type ImageRec, type Patient } from "@/lib/api";
import { useAuth } from "@/lib/auth";

const pending = (s: string) => s === "queued" || s === "processing";

export default function PatientDetail() {
  const { id } = useParams<{ id: string }>();
  const { user } = useAuth();
  const qc = useQueryClient();
  const docInput = useRef<HTMLInputElement>(null);
  const imgInput = useRef<HTMLInputElement>(null);
  const [modality, setModality] = useState("CXR");
  const [expanded, setExpanded] = useState<string | null>(null);
  const canImage = user && ["clinician", "radiologist", "admin"].includes(user.role);
  const canWrite = !!user && ["clinician", "admin"].includes(user.role);
  const canSeeAccess = !!user && ["clinician", "radiologist", "admin"].includes(user.role);

  const patient = useQuery({ queryKey: ["patient", id], queryFn: () => api.get<Patient>(`/patients/${id}`) });
  const docs = useQuery({
    queryKey: ["docs", id],
    queryFn: () => api.get<Doc[]>(`/documents?patient_id=${id}`),
    // Poll only while the pipeline is still working on something.
    refetchInterval: (q) => (q.state.data?.some((d) => pending(d.status)) ? 2500 : false),
  });
  const images = useQuery({
    queryKey: ["images", id],
    queryFn: () => api.get<ImageRec[]>(`/images?patient_id=${id}`),
    refetchInterval: (q) => (q.state.data?.some((d) => pending(d.status)) ? 2500 : false),
  });

  const upload = useMutation({
    mutationFn: async ({ kind, file }: { kind: "doc" | "img"; file: File }) => {
      const form = new FormData();
      form.append("file", file);
      form.append("patient_id", id);
      if (kind === "img") form.append("modality", modality);
      return api.upload(kind === "doc" ? "/documents" : "/images", form);
    },
    onSuccess: (_, v) => qc.invalidateQueries({ queryKey: [v.kind === "doc" ? "docs" : "images", id] }),
  });

  const removeDoc = useMutation({
    mutationFn: (docId: string) => api.del(`/documents/${docId}`),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["docs", id] }),
  });

  const onPick = (kind: "doc" | "img") => (e: React.ChangeEvent<HTMLInputElement>) => {
    Array.from(e.target.files ?? []).forEach((file) => upload.mutate({ kind, file }));
    e.target.value = "";
  };

  const p = patient.data;
  return (
    <>
      <PageHeader title={p?.full_name ?? "Patient"}
        subtitle={p ? `MRN ${p.mrn} · DOB ${p.dob ?? "—"} · ${p.sex ?? "—"}` : undefined}
        action={<Link href={`/chat?patient=${id}`} className="btn btn-primary"><MessageSquareText className="size-4" /> Ask AI about this patient</Link>} />
      <ErrorNote error={patient.error || upload.error || removeDoc.error} />

      <div className="grid gap-6 lg:grid-cols-2">
        <section className="card p-4">
          <div className="mb-3 flex items-center justify-between gap-2">
            <h2 className="flex items-center gap-2 text-sm font-semibold"><FileText className="size-4" /> Medical documents</h2>
            <button className="btn btn-ghost" onClick={() => docInput.current?.click()}><Upload className="size-4" /> Upload</button>
            <input ref={docInput} type="file" multiple hidden accept=".pdf,.png,.jpg,.jpeg,.tif,.tiff,.txt" onChange={onPick("doc")} />
          </div>
          <p className="mb-3 text-xs text-muted">PDF, scans or photos. Text is extracted (OCR when needed), indexed and summarised in the background.</p>
          <ul className="divide-y divide-border">
            {docs.data?.map((d) => (
              <li key={d.id} className="py-3">
                <button className="flex w-full items-start justify-between gap-3 text-left" onClick={() => setExpanded(expanded === d.id ? null : d.id)}>
                  <div className="min-w-0">
                    <div className="truncate text-sm font-medium">{d.filename}</div>
                    <div className="text-xs text-muted">
                      {d.doc_type ?? "Document"} · {new Date(d.created_at).toLocaleString()}
                      {d.page_count ? ` · ${d.page_count} p` : ""}{d.ocr_pages ? ` (${d.ocr_pages} OCR)` : ""}
                      {d.processing_ms ? ` · ${(d.processing_ms / 1000).toFixed(1)} s` : ""}
                    </div>
                  </div>
                  <StatusBadge status={d.status} />
                </button>
                {expanded === d.id && (
                  <div className="mt-2 space-y-2 rounded-lg bg-surface-2 p-3 text-sm">
                    {d.error && <p className="text-danger">{d.error}</p>}
                    {d.summary && <p>{d.summary}</p>}
                    {d.entities && (["conditions", "medications", "allergies", "abnormal_findings"] as const).map((k) =>
                      d.entities![k]?.length ? (
                        <div key={k}><span className="text-xs font-medium capitalize text-muted">{k.replace("_", " ")}: </span>{d.entities![k].join(", ")}</div>
                      ) : null)}
                    {d.entities?.labs?.length > 0 && (
                      <table className="mt-1 w-full text-xs">
                        <tbody>
                          {d.entities!.labs.map((l: any, i: number) => (
                            <tr key={i} className={["high", "low", "critical"].includes(l.flag) ? "text-danger" : ""}>
                              <td className="py-0.5 pr-2">{l.name}</td><td className="pr-2 tabular-nums">{l.value} {l.unit}</td><td>{l.flag !== "unknown" ? l.flag : ""}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    )}
                    <a className="text-xs font-medium text-accent" href="#" onClick={async (e) => {
                      e.preventDefault();
                      window.open(await api.blobUrl(`/documents/${d.id}/file`), "_blank");
                    }}>Open original</a>
                    {(canWrite || user?.role === "patient") && (
                      <button className="ml-4 inline-flex items-center gap-1 text-xs font-medium text-danger" disabled={removeDoc.isPending}
                        onClick={() => window.confirm(`Delete "${d.filename}"? It will also be removed from search and the assistant.`) && removeDoc.mutate(d.id)}>
                        <Trash2 className="size-3" /> Delete
                      </button>
                    )}
                  </div>
                )}
              </li>
            ))}
            {docs.data?.length === 0 && <li className="py-6 text-center text-sm text-muted">No documents yet.</li>}
          </ul>
        </section>

        <section className="card p-4">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <h2 className="flex items-center gap-2 text-sm font-semibold"><ImageIcon className="size-4" /> Medical imaging</h2>
            {canImage && (
              <div className="flex gap-2">
                <select className="input w-auto" value={modality} onChange={(e) => setModality(e.target.value)}>
                  <option value="CXR">Chest X-ray</option><option value="CT">CT</option><option value="MRI">MRI</option>
                </select>
                <button className="btn btn-ghost" onClick={() => imgInput.current?.click()}><Upload className="size-4" /> Upload</button>
                <input ref={imgInput} type="file" hidden accept=".png,.jpg,.jpeg,.dcm" onChange={onPick("img")} />
              </div>
            )}
          </div>
          <p className="mb-3 text-xs text-muted">Chest X-rays are analysed by DenseNet121 with Grad-CAM heatmaps. Other modalities get a flagged, unvalidated description.</p>
          <ul className="divide-y divide-border">
            {images.data?.map((im) => {
              const positives = im.prediction?.findings.filter((f) => f.positive) ?? [];
              return (
                <li key={im.id} className="py-3">
                  <Link href={`/images/${im.id}`} className="flex items-start justify-between gap-3">
                    <div className="min-w-0">
                      <div className="truncate text-sm font-medium">{im.filename}</div>
                      <div className="text-xs text-muted">{im.modality} · {new Date(im.created_at).toLocaleString()}</div>
                      {positives.length > 0 && (
                        <div className="mt-1 flex flex-wrap gap-1">
                          {positives.slice(0, 4).map((f) => (
                            <span key={f.label} className={`rounded px-1.5 py-0.5 text-xs ${f.validated ? "bg-danger-soft text-danger" : "bg-warn-soft text-warn"}`}>
                              {f.label} {Math.round(f.probability * 100)}%
                            </span>
                          ))}
                        </div>
                      )}
                    </div>
                    <StatusBadge status={im.status} />
                  </Link>
                </li>
              );
            })}
            {images.data?.length === 0 && <li className="py-6 text-center text-sm text-muted">No images yet.</li>}
          </ul>
        </section>
      </div>
      {canSeeAccess && <AccessCard patientId={id} canWrite={canWrite} selfId={user!.id} />}
    </>
  );
}

function AccessCard({ patientId, canWrite, selfId }: { patientId: string; canWrite: boolean; selfId: string }) {
  const qc = useQueryClient();
  const [teamEmail, setTeamEmail] = useState("");
  const [accountEmail, setAccountEmail] = useState("");
  const access = useQuery({ queryKey: ["access", patientId], queryFn: () => api.get<Access>(`/patients/${patientId}/access`) });
  const refresh = () => qc.invalidateQueries({ queryKey: ["access", patientId] });
  const addMember = useMutation({
    mutationFn: () => api.post(`/patients/${patientId}/care-team`, { email: teamEmail.trim() }),
    onSuccess: () => { setTeamEmail(""); refresh(); },
  });
  const removeMember = useMutation({ mutationFn: (uid: string) => api.del(`/patients/${patientId}/care-team/${uid}`), onSuccess: refresh });
  const link = useMutation({
    mutationFn: () => api.put(`/patients/${patientId}/patient-account`, { email: accountEmail.trim() }),
    onSuccess: () => { setAccountEmail(""); refresh(); },
  });
  const unlink = useMutation({ mutationFn: () => api.del(`/patients/${patientId}/patient-account`), onSuccess: refresh });
  const a = access.data;

  return (
    <section className="card mt-6 p-4">
      <h2 className="flex items-center gap-2 text-sm font-semibold"><ShieldCheck className="size-4" /> Who can see this record</h2>
      <p className="mb-3 mt-0.5 text-xs text-muted">Only the care team and the patient&apos;s own account can open this record. Every access is written to the audit log.</p>
      <ErrorNote error={access.error || addMember.error || removeMember.error || link.error || unlink.error} />
      <div className="mt-3 grid gap-6 lg:grid-cols-2">
        <div>
          <h3 className="mb-2 text-xs font-medium text-muted">Care team</h3>
          <ul className="divide-y divide-border text-sm">
            {a?.care_team.map((m) => (
              <li key={m.id} className="flex items-center justify-between gap-3 py-2">
                <span className="min-w-0"><span className="font-medium">{m.full_name}</span>{m.id === selfId && " (you)"}
                  <span className="block truncate text-xs text-muted">{m.email} · {m.role}</span></span>
                {canWrite && m.id !== selfId && (
                  <button className="rounded p-1.5 text-muted hover:text-danger" aria-label={`Remove ${m.full_name} from the care team`}
                    onClick={() => removeMember.mutate(m.id)}><X className="size-4" /></button>
                )}
              </li>
            ))}
            {a?.care_team.length === 0 && <li className="py-2 text-muted">No care team yet. Administrators can still see this record.</li>}
          </ul>
          {canWrite && (
            <form className="mt-3 flex gap-2" onSubmit={(e) => { e.preventDefault(); addMember.mutate(); }}>
              <input className="input" type="email" required placeholder="Colleague's account email" aria-label="Colleague's account email" value={teamEmail} onChange={(e) => setTeamEmail(e.target.value)} />
              <button className="btn btn-ghost shrink-0" disabled={addMember.isPending}>Add to team</button>
            </form>
          )}
        </div>
        <div>
          <h3 className="mb-2 text-xs font-medium text-muted">Patient&apos;s own account</h3>
          {a?.patient_account ? (
            <div className="flex items-center justify-between gap-3 text-sm">
              <span className="min-w-0"><span className="font-medium">{a.patient_account.full_name}</span>
                <span className="block truncate text-xs text-muted">{a.patient_account.email}</span></span>
              {canWrite && <button className="btn btn-ghost shrink-0" disabled={unlink.isPending} onClick={() => unlink.mutate()}>Unlink</button>}
            </div>
          ) : (
            <p className="text-sm text-muted">Not linked. The patient cannot see this record until their account is linked.</p>
          )}
          {canWrite && !a?.patient_account && (
            <form className="mt-3 flex gap-2" onSubmit={(e) => { e.preventDefault(); link.mutate(); }}>
              <input className="input" type="email" required placeholder="Patient's account email" aria-label="Patient's account email" value={accountEmail} onChange={(e) => setAccountEmail(e.target.value)} />
              <button className="btn btn-ghost shrink-0" disabled={link.isPending}>Link account</button>
            </form>
          )}
        </div>
      </div>
    </section>
  );
}
