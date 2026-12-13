#!/bin/bash
# .claude/hooks/guard.sh (Listing 7): exit 2 blocks the call.
# Blocks any agent edit to the risk limits, secrets, the trading registry, the engine config
# and the live-trading approval file.
f=$(jq -r '.tool_input.file_path // empty')
case "$f" in
  *risk/*|*.env*|*registry/approved.json|*config/engine.toml|*LIVE_APPROVED*)
    echo "blocked: $f is operator-only" >&2; exit 2 ;;
esac
exit 0
