#!/bin/sh
# Inside the sandbox container (sandbox-agent.sh mounts it as the entrypoint): the key from its read-only file, then the command
# for at most AGENT_TIMEOUT_S seconds.
ANTHROPIC_AUTH_TOKEN=$(cat /run/model-key) && [ -n "$ANTHROPIC_AUTH_TOKEN" ] || { echo "no key in /run/model-key" >&2; exit 1; }
export ANTHROPIC_AUTH_TOKEN
exec timeout -k 5 "${AGENT_TIMEOUT_S:-1200}" "$@"
