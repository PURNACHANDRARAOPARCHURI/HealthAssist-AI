"use client";

import { useQuery, useQueryClient } from "@tanstack/react-query";
import { BookOpen, Check, Loader2, Plus, Send, Square, Trash2 } from "lucide-react";
import { useSearchParams } from "next/navigation";
import { Suspense, useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { ErrorNote, ValidationBadge } from "@/components/ui";
import { api, streamSSE, type ChatMessage, type Citation, type Patient } from "@/lib/api";

const AGENTS = [
  { key: "coordinator", label: "Coordinator" },
  { key: "document_analysis", label: "Documents" },
  { key: "retriever", label: "Retriever" },
  { key: "imaging", label: "Imaging" },
  { key: "reasoning", label: "Reasoning" },
  { key: "validator", label: "Validator" },
];

type Conv = { id: string; title: string; patient_id: string | null; created_at: string };

function linkCitations(md: string) {
  // Turn [S1] into a link to the matching source card below the answer.
  return md.replace(/\[([SDI]\d+)\]/g, "[[$1]](#cite-$1)");
}

function ChatInner() {
  const params = useSearchParams();
  const qc = useQueryClient();
  const [patientId, setPatientId] = useState(params.get("patient") ?? "");
  const [imageIds, setImageIds] = useState<string[]>(params.get("image") ? [params.get("image")!] : []);
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [streaming, setStreaming] = useState(false);
  const [done, setDone] = useState<Set<string>>(new Set());
  const [active, setActive] = useState<Set<string>>(new Set());
  const [error, setError] = useState<unknown>(null);
  const abortRef = useRef<AbortController | null>(null);
  const endRef = useRef<HTMLDivElement>(null);

  const patients = useQuery({ queryKey: ["patients", ""], queryFn: () => api.get<Patient[]>("/patients") });
  const convs = useQuery({ queryKey: ["conversations"], queryFn: () => api.get<Conv[]>("/conversations") });

  useEffect(() => endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" }), [messages]);

  async function openConversation(c: Conv) {
    setConversationId(c.id);
    setPatientId(c.patient_id ?? "");
    setMessages(await api.get<ChatMessage[]>(`/conversations/${c.id}/messages`));
  }

  async function removeConversation(c: Conv) {
    if (!window.confirm(`Delete the conversation "${c.title}"? This cannot be undone.`)) return;
    try {
      await api.del(`/conversations/${c.id}`);
      if (c.id === conversationId) newChat();
      qc.invalidateQueries({ queryKey: ["conversations"] });
    } catch (err) {
      setError(err);
    }
  }

  function newChat() {
    abortRef.current?.abort();
    setConversationId(null);
    setMessages([]);
    setImageIds([]);
  }

  async function send(e?: React.FormEvent) {
    e?.preventDefault();
    const text = input.trim();
    if (!text || streaming) return;
    setInput("");
    setError(null);
    setDone(new Set());
    setActive(new Set(["coordinator"]));
    setStreaming(true);
    setMessages((m) => [...m, { role: "user", content: text }, { role: "assistant", content: "" }]);
    const patch = (fn: (msg: ChatMessage) => ChatMessage) =>
      setMessages((m) => [...m.slice(0, -1), fn(m[m.length - 1])]);

    abortRef.current = new AbortController();
    try {
      await streamSSE("/chat/stream", {
        message: text,
        conversation_id: conversationId,
        patient_id: patientId || null,
        image_ids: imageIds,
      }, (event, data) => {
        switch (event) {
          case "meta":
            setConversationId(data.conversation_id);
            break;
          case "plan": {
            const p = data.plan;
            setActive(new Set([p.use_documents && "document_analysis", p.use_retrieval && "retriever", p.use_imaging && "imaging"].filter(Boolean) as string[]));
            break;
          }
          case "agent":
            setDone((s) => new Set(s).add(data.node));
            setActive((s) => {
              const n = new Set(s);
              n.delete(data.node);
              if (data.node !== "reasoning" && data.node !== "validator" && n.size === 0) n.add("reasoning");
              if (data.node === "reasoning") n.add("validator");
              return n;
            });
            break;
          case "token":
            patch((msg) => ({ ...msg, content: msg.content + data.text }));
            break;
          case "reset":
            patch((msg) => ({ ...msg, content: "" }));
            setActive(new Set(["reasoning"]));
            break;
          case "done":
            patch(() => ({ id: data.message_id, role: "assistant", content: data.answer, citations: data.citations,
              meta: { model: data.model, latency_ms: data.latency_ms, timings: data.timings, validation: data.validation, disclaimer: data.disclaimer } }));
            break;
          case "error":
            setError(new Error(data.message));
            break;
        }
      }, abortRef.current.signal);
    } catch (err) {
      if ((err as Error).name !== "AbortError") setError(err);
    } finally {
      setStreaming(false);
      setActive(new Set());
      qc.invalidateQueries({ queryKey: ["conversations"] });
    }
  }

  return (
    <div className="grid h-[calc(100vh-3rem)] gap-4 lg:grid-cols-[16rem_minmax(0,1fr)]">
      <aside className="card hidden flex-col overflow-hidden lg:flex">
        <div className="border-b border-border p-3">
          <button className="btn btn-ghost w-full" onClick={newChat}><Plus className="size-4" /> New conversation</button>
        </div>
        <ul className="flex-1 overflow-y-auto p-2">
          {convs.data?.map((c) => (
            <li key={c.id} className={`group flex items-center rounded-lg ${c.id === conversationId ? "bg-accent-soft text-accent" : "hover:bg-surface-2"}`}>
              <button onClick={() => openConversation(c)} className="min-w-0 flex-1 truncate px-3 py-2 text-left text-sm">
                {c.title}
              </button>
              <button onClick={() => removeConversation(c)} aria-label={`Delete conversation: ${c.title}`}
                className="mr-1 rounded p-1.5 text-muted opacity-0 hover:text-danger focus:opacity-100 group-hover:opacity-100">
                <Trash2 className="size-3.5" />
              </button>
            </li>
          ))}
        </ul>
      </aside>

      <section className="card flex min-h-0 flex-col">
        <header className="flex flex-wrap items-center gap-2 border-b border-border p-3">
          <select className="input w-auto min-w-48" value={patientId} disabled={!!conversationId}
            onChange={(e) => setPatientId(e.target.value)}>
            <option value="">No patient (medical knowledge only)</option>
            {patients.data?.map((p) => <option key={p.id} value={p.id}>{p.full_name} · {p.mrn}</option>)}
          </select>
          {imageIds.length > 0 && <span className="rounded-full bg-accent-soft px-2 py-1 text-xs text-accent">{imageIds.length} image attached</span>}
          <div className="ml-auto flex flex-wrap gap-1">
            {AGENTS.map((a) => (
              <span key={a.key} className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-medium ${
                active.has(a.key) ? "bg-accent-soft text-accent" : done.has(a.key) ? "bg-ok-soft text-ok" : "bg-surface-2 text-muted"}`}>
                {active.has(a.key) ? <Loader2 className="size-3 animate-spin" /> : done.has(a.key) ? <Check className="size-3" /> : null}
                {a.label}
              </span>
            ))}
          </div>
        </header>

        <div className="flex-1 space-y-5 overflow-y-auto p-4">
          {messages.length === 0 && (
            <div className="mx-auto mt-16 max-w-md text-center text-sm text-muted">
              <p className="text-base font-medium text-text">Ask about a patient&apos;s records, labs, imaging or clinical guidelines.</p>
              <p className="mt-2">Every answer cites its sources and is checked by a validator agent before you see the final version.</p>
            </div>
          )}
          {messages.map((m, i) => m.role === "user" ? (
            <div key={i} className="flex justify-end">
              <div className="max-w-[80%] whitespace-pre-wrap rounded-2xl rounded-br-sm bg-accent px-4 py-2.5 text-sm text-white">{m.content}</div>
            </div>
          ) : (
            <AssistantMessage key={i} msg={m} streaming={streaming && i === messages.length - 1} />
          ))}
          <ErrorNote error={error} />
          <div ref={endRef} />
        </div>

        <form onSubmit={send} className="flex gap-2 border-t border-border p-3">
          <textarea className="input min-h-11 resize-none" rows={1} placeholder="Ask a clinical question…" value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); } }} />
          {streaming ? (
            <button type="button" className="btn btn-ghost" onClick={() => abortRef.current?.abort()} aria-label="Stop"><Square className="size-4" /></button>
          ) : (
            <button className="btn btn-primary" disabled={!input.trim()} aria-label="Send"><Send className="size-4" /></button>
          )}
        </form>
      </section>
    </div>
  );
}

function AssistantMessage({ msg, streaming }: { msg: ChatMessage; streaming: boolean }) {
  const v = msg.meta?.validation;
  return (
    <div className="max-w-[92%]" onClick={(e) => {
      // A citation link points into the collapsed sources list: open it so the jump lands.
      const href = (e.target as HTMLElement).closest("a")?.getAttribute("href");
      if (href?.startsWith("#cite-")) e.currentTarget.querySelector("details")?.setAttribute("open", "");
    }}>
      <div className="prose-clinical text-sm">
        {msg.content ? <ReactMarkdown remarkPlugins={[remarkGfm]}>{linkCitations(msg.content)}</ReactMarkdown>
          : <span className="inline-flex items-center gap-2 text-muted"><Loader2 className="size-4 animate-spin" /> Agents are working…</span>}
        {streaming && msg.content && <span className="ml-0.5 inline-block h-4 w-1.5 animate-pulse bg-accent align-middle" />}
      </div>
      {!streaming && msg.meta && (
        <div className="mt-2 flex flex-wrap items-center gap-2 text-xs text-muted">
          {v && <ValidationBadge passed={v.passed} score={v.grounded_score} />}
          {msg.meta.timings?.ttft != null && <span>first token {Math.round(msg.meta.timings.ttft)} ms</span>}
          {msg.meta.latency_ms != null && <span>· total {(msg.meta.latency_ms / 1000).toFixed(1)} s</span>}
          {msg.meta.model && <span>· {msg.meta.model}</span>}
        </div>
      )}
      {!!msg.citations?.length && <Sources citations={msg.citations} />}
      {!streaming && msg.meta?.disclaimer && <p className="mt-2 text-[11px] text-muted">{msg.meta.disclaimer}</p>}
    </div>
  );
}

function Sources({ citations }: { citations: Citation[] }) {
  return (
    <details className="mt-3 rounded-lg border border-border">
      <summary className="flex cursor-pointer items-center gap-2 px-3 py-2 text-xs font-medium text-muted">
        <BookOpen className="size-3.5" /> {citations.length} sources
      </summary>
      <ul className="space-y-2 border-t border-border p-3">
        {citations.map((c) => (
          <li key={c.id} id={`cite-${c.id}`} className="text-xs">
            <div className="flex items-center gap-2">
              <span className="rounded bg-accent-soft px-1.5 font-mono text-accent">{c.id}</span>
              <span className="font-medium">{c.title}</span>
              {c.knowledge_base && <span className="text-muted">· knowledge base</span>}
            </div>
            <p className="mt-1 line-clamp-3 text-muted">{c.snippet}</p>
          </li>
        ))}
      </ul>
    </details>
  );
}

export default function ChatPage() {
  return (
    <Suspense fallback={null}>
      <ChatInner />
    </Suspense>
  );
}
