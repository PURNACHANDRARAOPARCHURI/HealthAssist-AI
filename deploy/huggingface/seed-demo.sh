#!/usr/bin/env bash
# Loads the demo: a public clinician account and 12 synthetic patients (72 documents) on its care team.
# Runs once per boot after the API and model servers are up. Set DEMO_SEED=false to skip.
set -uo pipefail
[ "${DEMO_SEED:-true}" = "true" ] || { echo "seed: DEMO_SEED is not true, skipping"; exit 0; }

wait_http() {
  for _ in $(seq 1 360); do
    curl -fs "$1" > /dev/null 2>&1 && return 0
    sleep 5
  done
  echo "seed: gave up waiting for $1"
  return 1
}
wait_http http://127.0.0.1:8000/readyz || exit 1
wait_http http://127.0.0.1:8081/health || exit 1

curl -s -o /dev/null -X POST http://127.0.0.1:8000/api/v1/auth/register \
  -H 'Content-Type: application/json' \
  -d "{\"email\": \"${DEMO_EMAIL}\", \"password\": \"${DEMO_PASSWORD}\", \"full_name\": \"Demo Clinician\", \"role\": \"clinician\"}"

cd /app/eval
/opt/api/bin/python build_datasets.py --only corpus
/opt/api/bin/python seed_corpus.py --share-with "${DEMO_EMAIL}" --timeout 1800
echo "seed: done"
