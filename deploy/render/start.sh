#!/usr/bin/env bash
# Container start on Render: NGINX first (so the port opens at once and shows a "starting" page),
# then migrations and demo data, then the Next.js app and the API. If any process exits, the
# container exits and Render restarts it.
set -euo pipefail
export PORT="${PORT:-10000}"

# Render hands out postgres:// or postgresql:// URLs; the app uses the asyncpg driver.
case "${DATABASE_URL:-}" in
  postgres://*)   DATABASE_URL="postgresql+asyncpg://${DATABASE_URL#postgres://}" ;;
  postgresql://*) DATABASE_URL="postgresql+asyncpg://${DATABASE_URL#postgresql://}" ;;
esac
export DATABASE_URL

mkdir -p /tmp/nginx
sed "s/__PORT__/${PORT}/" /app/deploy/render/nginx.conf > /tmp/nginx/nginx.conf
nginx -e stderr -c /tmp/nginx/nginx.conf &

python /app/deploy/render/prepare.py

(cd /app/web && PORT=3000 HOSTNAME=127.0.0.1 NODE_ENV=production NODE_OPTIONS=--max-old-space-size=128 \
  exec node server.js) &
(cd /app/backend && exec uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1 \
  --timeout-keep-alive 75) &

wait -n
exit $?
