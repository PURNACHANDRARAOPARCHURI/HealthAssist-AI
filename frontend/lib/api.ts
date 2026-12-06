// API client. The access token lives in memory only (so XSS cannot read it from storage); the
// refresh token is an httpOnly SameSite=strict cookie scoped to /api/v1/auth.

const BASE = "/api/v1";
let accessToken: string | null = null;
let refreshing: Promise<boolean> | null = null;

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

export function setAccessToken(token: string | null) {
  accessToken = token;
}

export async function refreshSession(): Promise<boolean> {
  // De-duplicate concurrent refreshes (refresh tokens are single-use).
  refreshing ??= (async () => {
    try {
      const r = await fetch(`${BASE}/auth/refresh`, { method: "POST", credentials: "include" });
      if (!r.ok) return false;
      accessToken = (await r.json()).access_token;
      return true;
    } catch {
      return false;
    } finally {
      setTimeout(() => (refreshing = null), 0);
    }
  })();
  return refreshing;
}

async function raw(path: string, init: RequestInit = {}, retry = true): Promise<Response> {
  const headers = new Headers(init.headers);
  if (accessToken) headers.set("Authorization", `Bearer ${accessToken}`);
  if (init.body && !(init.body instanceof FormData)) headers.set("Content-Type", "application/json");
  const res = await fetch(`${BASE}${path}`, { ...init, headers, credentials: "include" });
  if (res.status === 401 && retry && (await refreshSession())) return raw(path, init, false);
  if (!res.ok) {
    let msg = res.statusText;
    try {
      const body = await res.json();
      msg = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail ?? body);
    } catch {}
    throw new ApiError(res.status, msg);
  }
  return res;
}

export const api = {
  get: async <T>(path: string) => (await raw(path)).json() as Promise<T>,
  post: async <T>(path: string, body?: unknown) =>
    (await raw(path, { method: "POST", body: body === undefined ? undefined : JSON.stringify(body) }))
      .json()
      .catch(() => undefined) as Promise<T>,
  put: async <T>(path: string, body?: unknown) =>
    (await raw(path, { method: "PUT", body: body === undefined ? undefined : JSON.stringify(body) })).json() as Promise<T>,
  del: async (path: string) => {
    await raw(path, { method: "DELETE" });
  },
  upload: async <T>(path: string, form: FormData) => (await raw(path, { method: "POST", body: form })).json() as Promise<T>,
  blobUrl: async (path: string) => URL.createObjectURL(await (await raw(path)).blob()),
};

export type SSEHandler = (event: string, data: any) => void;

/** POST + Server-Sent Events over fetch (EventSource cannot POST or send auth headers). */
export async function streamSSE(path: string, body: unknown, onEvent: SSEHandler, signal?: AbortSignal) {
  const res = await raw(path, { method: "POST", body: JSON.stringify(body), signal });
  const reader = res.body!.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += value.replace(/\r\n/g, "\n");
    let idx: number;
    while ((idx = buffer.indexOf("\n\n")) >= 0) {
      const frame = buffer.slice(0, idx);
      buffer = buffer.slice(idx + 2);
      let event = "message";
      const data: string[] = [];
      for (const line of frame.split("\n")) {
        if (line.startsWith("event:")) event = line.slice(6).trim();
        else if (line.startsWith("data:")) data.push(line.slice(5).trimStart());
      }
      if (data.length) {
        try {
          onEvent(event, JSON.parse(data.join("\n")));
        } catch {
          /* ping or non-JSON frame */
        }
      }
    }
  }
}

// ---------------------------------------------------------------- types
export type User = { id: string; email: string; full_name: string; role: string; created_at: string };
export type Patient = { id: string; mrn: string; full_name: string; dob: string | null; sex: string | null; created_at: string };
export type Doc = {
  id: string; patient_id: string | null; filename: string; status: string; doc_type: string | null;
  summary: string | null; entities: Record<string, any> | null; page_count: number | null;
  ocr_pages: number | null; error: string | null; processing_ms: number | null; created_at: string;
};
export type Member = { id: string; email: string; full_name: string; role: string };
export type Access = { care_team: Member[]; patient_account: Member | null };
export type Finding = { label: string; probability: number; positive: boolean; validated: boolean };
export type ImageRec = {
  id: string; patient_id: string; filename: string; modality: string; status: string; error: string | null;
  created_at: string;
  prediction: { model_name: string; model_version: string; findings: Finding[]; latency_ms: number; has_heatmap: boolean } | null;
};
export type Citation = { id: string; kind: string; ref: string; document_id?: string; title: string; snippet: string; score?: number; knowledge_base?: boolean };
export type Validation = {
  passed: boolean; grounded_score: number; citation_coverage: number; invalid_citations: string[];
  unsupported_claims: string[]; judge: boolean;
};
export type ChatMessage = {
  id?: string; role: "user" | "assistant"; content: string; citations?: Citation[] | null;
  meta?: { model?: string; latency_ms?: number; timings?: Record<string, number>; validation?: Validation; disclaimer?: string } | null;
};
