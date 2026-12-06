---
title: HealthAssist AI
emoji: 🩺
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
short_description: Multi-agent medical document and imaging assistant
---

# HealthAssist AI: live demo

A multi-agent assistant for clinical documents and medical images: hybrid search (pgvector + full-text
search + reranking), structured extraction, chest X-ray analysis with Grad-CAM, and answers that cite
their sources and are checked by a validator before you see them.

**Source code, architecture and workflows:** https://github.com/PURNACHANDRARAOPARCHURI/HealthAssist-AI

## Try it

Sign in with the public demo account:

| Email | Password |
|---|---|
| `demo@example.com` | `HealthAssist-demo` |

It's a clinician on the care team of 12 fictional patients (MRNs `EVAL-1001` to `EVAL-1012`). Open
**AI Assistant**, pick a patient and ask, for example, *"Summarise abnormal labs and current
medications."* You can also register your own account.

## Please note

- **Demo only: never upload real patient data.** Everything here is synthetic, and anyone using
  the demo account can see what you upload.
- The Space sleeps after a period with no visitors. The first visit afterwards takes a few minutes while
  the models load, and all data is reset when it restarts.
- It runs on a free 2-CPU machine, so answers are slower than on a real deployment. The AI features use
  a free-tier Gemini key with usage limits, so they may pause briefly when the demo is busy.
- HealthAssist AI is decision-support software, not a medical device.

## How this Space is built

The Dockerfile downloads the code from the GitHub repository's `main` branch and runs the whole Docker
Compose stack in one container under supervisord: Postgres + pgvector, Redis, SeaweedFS S3, two text
embedding servers (bge-m3 and bge-reranker-v2-m3), the DenseNet121 service, the FastAPI API and worker,
the Next.js app and NGINX. See
[`deploy/huggingface/`](https://github.com/PURNACHANDRARAOPARCHURI/HealthAssist-AI/tree/main/deploy/huggingface).

Space settings: secret `GEMINI_API_KEY` (required for AI features); optional `JWT_SECRET`,
`ADMIN_EMAIL` and `ADMIN_PASSWORD`; set the variable `DEMO_SEED=false` to start empty.
