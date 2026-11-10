"use client";

import { useQuery } from "@tanstack/react-query";
import { MessageSquareText } from "lucide-react";
import Link from "next/link";
import { useParams } from "next/navigation";
import { useEffect, useState } from "react";
import { ErrorNote, PageHeader, StatusBadge } from "@/components/ui";
import { api, type ImageRec } from "@/lib/api";

export default function ImageDetail() {
  const { id } = useParams<{ id: string }>();
  const [showHeat, setShowHeat] = useState(true);
  const [src, setSrc] = useState<{ img?: string; heat?: string }>({});

  const image = useQuery({
    queryKey: ["image", id],
    queryFn: () => api.get<ImageRec>(`/images/${id}`),
    refetchInterval: (q) => (["queued", "processing"].includes(q.state.data?.status ?? "") ? 2000 : false),
  });
  const im = image.data;

  useEffect(() => {
    let urls: string[] = [];
    (async () => {
      if (!im) return;
      // Browsers cannot render DICOM; for those, show the server-rendered heatmap PNG only.
      const isDicom = im.filename.toLowerCase().endsWith(".dcm");
      const img = isDicom ? undefined : await api.blobUrl(`/images/${id}/file`).catch(() => undefined);
      const heat = im.prediction?.has_heatmap ? await api.blobUrl(`/images/${id}/heatmap`).catch(() => undefined) : undefined;
      urls = [img, heat].filter(Boolean) as string[];
      setSrc({ img, heat });
    })();
    return () => urls.forEach(URL.revokeObjectURL);
  }, [id, im?.status, im?.prediction?.has_heatmap]); // eslint-disable-line react-hooks/exhaustive-deps

  const shown = showHeat && src.heat ? src.heat : src.img;

  return (
    <>
      <PageHeader title={im?.filename ?? "Image"} subtitle={im ? `${im.modality} · ${new Date(im.created_at).toLocaleString()}` : undefined}
        action={im && (
          <Link className="btn btn-primary" href={`/chat?patient=${im.patient_id}&image=${im.id}`}>
            <MessageSquareText className="size-4" /> Discuss with AI
          </Link>
        )} />
      <ErrorNote error={image.error} />
      {im && (
        <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
          <section className="card overflow-hidden">
            <div className="flex items-center justify-between border-b border-border px-4 py-2.5">
              <StatusBadge status={im.status} />
              {src.heat && (
                <label className="flex items-center gap-2 text-sm">
                  <input type="checkbox" checked={showHeat} onChange={(e) => setShowHeat(e.target.checked)} /> Grad-CAM overlay
                </label>
              )}
            </div>
            <div className="flex aspect-square items-center justify-center bg-black">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              {shown ? <img src={shown} alt="Medical image" className="max-h-full max-w-full object-contain" /> :
                <span className="text-sm text-neutral-400">Preview unavailable</span>}
            </div>
          </section>

          <section className="card p-4">
            <h2 className="mb-1 text-sm font-semibold">Model findings</h2>
            {im.prediction ? (
              <>
                <p className="mb-3 text-xs text-muted">
                  {im.prediction.model_name} ({im.prediction.model_version}) · {Math.round(im.prediction.latency_ms)} ms.
                  Findings marked <b>validated</b> passed the AUROC ≥ 0.90 gate on our held-out set.
                </p>
                <ul className="space-y-2">
                  {im.prediction.findings.map((f) => (
                    <li key={f.label} className="grid grid-cols-[minmax(0,10rem)_1fr_3rem] items-center gap-3 text-sm">
                      <span className="flex items-center gap-1.5 truncate">
                        <span className={f.positive ? "font-medium" : "text-muted"}>{f.label}</span>
                        {f.validated && <span className="rounded bg-ok-soft px-1 text-[10px] text-ok">validated</span>}
                      </span>
                      <span className="h-2 rounded-full bg-surface-2">
                        <span className={`block h-2 rounded-full ${f.positive ? (f.validated ? "bg-danger" : "bg-warn") : "bg-muted/40"}`}
                          style={{ width: `${Math.max(2, f.probability * 100)}%` }} />
                      </span>
                      <span className="text-right tabular-nums text-muted">{Math.round(f.probability * 100)}%</span>
                    </li>
                  ))}
                </ul>
                <p className="mt-4 rounded-lg bg-warn-soft px-3 py-2 text-xs text-warn">
                  Decision support only. A radiologist must review every finding before it is used clinically.
                </p>
              </>
            ) : im.status === "failed" ? (
              <p className="text-sm text-danger">{im.error}</p>
            ) : (
              <p className="text-sm text-muted">Analysis in progress…</p>
            )}
          </section>
        </div>
      )}
    </>
  );
}
