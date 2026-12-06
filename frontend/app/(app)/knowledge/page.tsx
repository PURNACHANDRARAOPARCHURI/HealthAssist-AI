"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Trash2, Upload } from "lucide-react";
import { useRef } from "react";
import { ErrorNote, PageHeader, StatusBadge } from "@/components/ui";
import { api, type Doc } from "@/lib/api";
import { useAuth } from "@/lib/auth";

const pending = (s: string) => s === "queued" || s === "processing";

export default function KnowledgeBasePage() {
  const { user } = useAuth();
  const qc = useQueryClient();
  const input = useRef<HTMLInputElement>(null);
  const isAdmin = user?.role === "admin";

  const docs = useQuery({
    queryKey: ["kb"],
    queryFn: () => api.get<Doc[]>("/documents?kb=true&limit=200"),
    refetchInterval: (q) => (q.state.data?.some((d) => pending(d.status)) ? 2500 : false),
  });
  const refresh = () => qc.invalidateQueries({ queryKey: ["kb"] });
  const upload = useMutation({
    mutationFn: (file: File) => {
      const form = new FormData();
      form.append("file", file);
      return api.upload("/documents", form);
    },
    onSuccess: refresh,
  });
  const remove = useMutation({ mutationFn: (id: string) => api.del(`/documents/${id}`), onSuccess: refresh });

  return (
    <>
      <PageHeader title="Knowledge base"
        subtitle="Guidelines and reference documents shared by everyone. The assistant can cite them in any conversation."
        action={isAdmin && (
          <>
            <button className="btn btn-primary" onClick={() => input.current?.click()} disabled={upload.isPending}>
              <Upload className="size-4" /> {upload.isPending ? "Uploading…" : "Add document"}
            </button>
            <input ref={input} type="file" multiple hidden accept=".pdf,.png,.jpg,.jpeg,.tif,.tiff,.txt"
              onChange={(e) => { Array.from(e.target.files ?? []).forEach((f) => upload.mutate(f)); e.target.value = ""; }} />
          </>
        )} />
      <ErrorNote error={docs.error || upload.error || remove.error} />
      {!isAdmin && <p className="mb-4 text-sm text-muted">Only administrators can add or remove knowledge base documents.</p>}
      <p className="mb-4 rounded-lg bg-warn-soft px-3 py-2 text-xs text-warn">
        Never upload patient records here: everything in the knowledge base is visible to every user.
      </p>

      <div className="card overflow-x-auto">
        <table className="w-full text-sm">
          <thead className="border-b border-border text-left text-xs text-muted">
            <tr>
              <th className="px-4 py-2.5 font-medium">Document</th><th className="px-4 py-2.5 font-medium">Type</th>
              <th className="px-4 py-2.5 font-medium">Added</th><th className="px-4 py-2.5 font-medium">Status</th>
              {isAdmin && <th className="px-4 py-2.5" />}
            </tr>
          </thead>
          <tbody>
            {docs.data?.map((d) => (
              <tr key={d.id} className="border-b border-border align-top last:border-0">
                <td className="px-4 py-2.5">
                  <div className="font-medium">{d.filename}</div>
                  {d.summary && <p className="mt-0.5 line-clamp-2 max-w-xl text-xs text-muted">{d.summary}</p>}
                  {d.error && <p className="mt-0.5 text-xs text-danger">{d.error}</p>}
                </td>
                <td className="px-4 py-2.5 text-muted">{d.doc_type ?? "—"}</td>
                <td className="whitespace-nowrap px-4 py-2.5 text-muted">{new Date(d.created_at).toLocaleDateString()}</td>
                <td className="px-4 py-2.5"><StatusBadge status={d.status} /></td>
                {isAdmin && (
                  <td className="px-4 py-2.5 text-right">
                    <button className="rounded p-1.5 text-muted hover:text-danger" aria-label={`Delete ${d.filename}`}
                      onClick={() => window.confirm(`Delete "${d.filename}" from the knowledge base?`) && remove.mutate(d.id)}>
                      <Trash2 className="size-4" />
                    </button>
                  </td>
                )}
              </tr>
            ))}
            {docs.data?.length === 0 && (
              <tr><td colSpan={isAdmin ? 5 : 4} className="px-4 py-8 text-center text-muted">
                The knowledge base is empty.{isAdmin ? " Add clinical guidelines or reference material to get started." : ""}
              </td></tr>
            )}
          </tbody>
        </table>
      </div>
    </>
  );
}
