#!/bin/bash
# Claude Code on a local model, in the agent-eval sandbox (Dockerfile): the task's working copy
# ($QWEN_CWD, set by run.py) is the only host path it sees. Arguments go to claude.
#   QWEN_PROXY=http://127.0.0.1:8399 QWEN_MODEL=my-model QWEN_BACKEND=http://127.0.0.1:8000 \
#   QWEN_KEY_FILE=... run.py --label x -- bash sandbox-agent.sh
# The window is read from the backend (vLLM's max_model_len); 65,536 if it cannot be read.
# The key goes in as a read-only file (with-key.sh reads it), so neither the process list nor docker inspect shows it. The container ends itself after
# AGENT_TIMEOUT_S (default 1200, as run.py's --timeout): a killed docker client leaves its container running. A proxy on this
# host's loopback needs the host network, any other gets the bridge; AGENT_DOCKER_NETWORK names another.
set -u
: "${QWEN_CWD:?}" "${QWEN_PROXY:?}" "${QWEN_MODEL:?}" "${QWEN_BACKEND:?}" "${QWEN_KEY_FILE:?}"
CTX=$(curl -s -m 5 "$QWEN_BACKEND/v1/models" | python3 -c 'import sys,json;print(json.load(sys.stdin)["data"][0]["max_model_len"])' 2>/dev/null)
case "${CTX:-}" in ''|*[!0-9]*) CTX=65536 ;; esac
T=${AGENT_TIMEOUT_S:-1200}
[[ $T =~ ^[1-9][0-9]*$ ]] || { echo "AGENT_TIMEOUT_S '$T' is not a number of seconds" >&2; exit 2; }
[ -s "$QWEN_KEY_FILE" ] || { echo "QWEN_KEY_FILE is missing or empty" >&2; exit 2; }
case "$QWEN_PROXY" in *://127.*|*://localhost*) NET=host ;; *) NET=bridge ;; esac
exec docker run --rm -i --network="${AGENT_DOCKER_NETWORK:-$NET}" --cap-drop=ALL --security-opt=no-new-privileges --pids-limit=512 --user "$(id -u):$(id -g)" \
  -v "$QWEN_CWD":/work -w /work -e HOME=/tmp/home -e CLAUDE_CONFIG_DIR=/tmp/home/.claude \
  -e ANTHROPIC_BASE_URL="$QWEN_PROXY" -v "$(realpath "$QWEN_KEY_FILE")":/run/model-key:ro \
  -e CLAUDE_CODE_SUBAGENT_MODEL="$QWEN_MODEL" -e DISABLE_AUTOUPDATER=1 \
  -e CLAUDE_CODE_MAX_CONTEXT_TOKENS="$CTX" -e CLAUDE_CODE_AUTO_COMPACT_WINDOW="$CTX" -e CLAUDE_AUTOCOMPACT_PCT_OVERRIDE=80 \
  -v "$(dirname "$(realpath "$0")")/with-key.sh":/run/with-key.sh:ro --entrypoint /run/with-key.sh -e AGENT_TIMEOUT_S="$T" \
  agent-eval:claude claude --dangerously-skip-permissions --model "$QWEN_MODEL" "$@"