#!/usr/bin/env bash
# Runs once when the codespace is created: writes .env with fresh secrets and a demo admin.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ ! -f .env ]; then
  cp .env.example .env
  set_var() { sed -i "s|^$1=.*|$1=$2|" .env; }

  set_var JWT_SECRET "$(openssl rand -base64 48 | tr -d '\n/+=')"
  set_var GEMINI_API_KEY "${GEMINI_API_KEY:-}"
  set_var ADMIN_EMAIL "admin@example.com"
  set_var ADMIN_PASSWORD "$(openssl rand -hex 8)"
fi

admin_email=$(sed -n 's/^ADMIN_EMAIL=//p' .env)
admin_password=$(sed -n 's/^ADMIN_PASSWORD=//p' .env)
gemini_note="Gemini API key: set."
if ! grep -qE '^GEMINI_API_KEY=.+' .env; then
  gemini_note="Gemini API key: NOT set. Add GEMINI_API_KEY to .env, then run: docker compose up -d"
fi

cat > .devcontainer/WELCOME.txt <<EOF

  HealthAssist AI is starting (the first start downloads about 3 GB of models: allow 5-10 minutes).

  Open the app:   Ports tab -> port 8080 "HealthAssist AI" -> globe icon
  API docs:       <same address>/api/docs
  Admin login:    $admin_email / $admin_password
  $gemini_note

  Check progress: docker compose ps        Logs: docker compose logs -f api worker
  Demo patients:  docker compose run --rm api python /eval/build_datasets.py
                  docker compose run --rm api python /eval/seed_corpus.py

EOF
cat .devcontainer/WELCOME.txt
