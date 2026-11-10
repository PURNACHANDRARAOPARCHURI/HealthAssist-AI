"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Plus } from "lucide-react";
import Link from "next/link";
import { useState } from "react";
import { ErrorNote, PageHeader } from "@/components/ui";
import { api, type Patient } from "@/lib/api";
import { useAuth } from "@/lib/auth";

export default function PatientsPage() {
  const { user } = useAuth();
  const qc = useQueryClient();
  const [q, setQ] = useState("");
  const [open, setOpen] = useState(false);
  const [form, setForm] = useState({ mrn: "", full_name: "", dob: "", sex: "unknown" });
  const canWrite = user && ["clinician", "admin"].includes(user.role);

  const patients = useQuery({
    queryKey: ["patients", q],
    queryFn: () => api.get<Patient[]>(`/patients${q ? `?q=${encodeURIComponent(q)}` : ""}`),
  });
  const create = useMutation({
    mutationFn: () => api.post<Patient>("/patients", { ...form, dob: form.dob || null }),
    onSuccess: () => {
      setOpen(false);
      setForm({ mrn: "", full_name: "", dob: "", sex: "unknown" });
      qc.invalidateQueries({ queryKey: ["patients"] });
    },
  });

  return (
    <>
      <PageHeader title="Patients" subtitle="Patients on your care team"
        action={canWrite && (
          <button className="btn btn-primary" onClick={() => setOpen(!open)}><Plus className="size-4" /> New patient</button>
        )} />

      {open && (
        <form className="card mb-4 grid gap-3 p-4 sm:grid-cols-5" onSubmit={(e) => { e.preventDefault(); create.mutate(); }}>
          <input className="input" placeholder="MRN" required value={form.mrn} onChange={(e) => setForm({ ...form, mrn: e.target.value })} />
          <input className="input sm:col-span-2" placeholder="Full name" required value={form.full_name} onChange={(e) => setForm({ ...form, full_name: e.target.value })} />
          <input className="input" type="date" value={form.dob} onChange={(e) => setForm({ ...form, dob: e.target.value })} />
          <select className="input" value={form.sex} onChange={(e) => setForm({ ...form, sex: e.target.value })}>
            <option value="unknown">Sex: unknown</option><option value="female">Female</option>
            <option value="male">Male</option><option value="other">Other</option>
          </select>
          <div className="sm:col-span-5 flex items-center gap-3">
            <button className="btn btn-primary" disabled={create.isPending}>Create</button>
            <ErrorNote error={create.error} />
          </div>
        </form>
      )}

      <input className="input mb-4 max-w-sm" placeholder="Search by name or MRN…" value={q} onChange={(e) => setQ(e.target.value)} />
      <ErrorNote error={patients.error} />

      <div className="card overflow-x-auto">
        <table className="w-full text-sm">
          <thead className="border-b border-border text-left text-xs text-muted">
            <tr><th className="px-4 py-2.5 font-medium">Name</th><th className="px-4 py-2.5 font-medium">MRN</th>
              <th className="px-4 py-2.5 font-medium">DOB</th><th className="px-4 py-2.5 font-medium">Sex</th></tr>
          </thead>
          <tbody>
            {patients.data?.map((p) => (
              <tr key={p.id} className="border-b border-border last:border-0 hover:bg-surface-2">
                <td className="px-4 py-2.5"><Link href={`/patients/${p.id}`} className="font-medium text-accent">{p.full_name}</Link></td>
                <td className="px-4 py-2.5 font-mono text-xs">{p.mrn}</td>
                <td className="px-4 py-2.5">{p.dob ?? "—"}</td>
                <td className="px-4 py-2.5 capitalize">{p.sex ?? "—"}</td>
              </tr>
            ))}
            {patients.data?.length === 0 && (
              <tr><td colSpan={4} className="px-4 py-8 text-center text-muted">No patients yet.</td></tr>
            )}
          </tbody>
        </table>
      </div>
    </>
  );
}
