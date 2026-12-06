#!/usr/bin/env bash
# Container start: prepare Postgres and run migrations, then hand every service to supervisord.
set -euo pipefail

mkdir -p "$HOME/s3" /tmp/nginx

# Without a JWT_SECRET Space secret, use a random one per boot (sign-ins end when the Space restarts).
if [ -z "${JWT_SECRET:-}" ]; then
  JWT_SECRET="$(head -c 48 /dev/urandom | base64 | tr -d '\n/+=')"
  export JWT_SECRET
fi

# Free Spaces have no persistent disk, so the cluster is usually created fresh on each boot.
PGBIN=/usr/lib/postgresql/17/bin
if [ ! -s "$PGDATA/PG_VERSION" ]; then
  pwfile="$(mktemp)"
  echo healthassist > "$pwfile"
  "$PGBIN/initdb" -D "$PGDATA" -U healthassist --pwfile="$pwfile" --encoding=UTF8 --locale=C.UTF-8 \
    --auth-local=trust --auth-host=scram-sha-256 > /dev/null
  rm -f "$pwfile"
fi

"$PGBIN/pg_ctl" -D "$PGDATA" -o "-c listen_addresses=127.0.0.1 -c unix_socket_directories=/tmp" -w start > /dev/null
if ! "$PGBIN/psql" -h /tmp -U healthassist -d postgres -tAc \
    "SELECT 1 FROM pg_database WHERE datname = 'healthassist'" | grep -q 1; then
  "$PGBIN/createdb" -h /tmp -U healthassist healthassist
fi
(
  cd /app/backend
  /opt/api/bin/alembic upgrade head
  /opt/api/bin/python -m app.cli bootstrap
)
"$PGBIN/pg_ctl" -D "$PGDATA" -m fast -w stop > /dev/null

exec /usr/bin/supervisord -c /app/deploy/huggingface/supervisord.conf
