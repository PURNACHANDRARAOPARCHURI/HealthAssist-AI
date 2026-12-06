#!/usr/bin/env bash
# Usage: wait-for.sh HOST:PORT [HOST:PORT ...] -- COMMAND [ARGS ...]
# Blocks until every TCP port accepts connections, then replaces itself with COMMAND.
while [ $# -gt 0 ] && [ "$1" != "--" ]; do
  hp="$1"
  shift
  until (exec 3<>"/dev/tcp/${hp%:*}/${hp#*:}") 2> /dev/null; do sleep 1; done
done
shift
exec "$@"
