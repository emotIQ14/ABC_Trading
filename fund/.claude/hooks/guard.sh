#!/bin/bash
# .claude/hooks/guard.sh (Listing 7): exit 2 blocks the call.
# Blocks any agent edit to the risk limits, secrets, or the trading registry.
f=$(jq -r '.tool_input.file_path // empty')
case "$f" in
  *risk/*|*.env*|*registry/approved.json|*config/engine.toml)
    echo "blocked: $f is operator-only" >&2; exit 2 ;;
esac
exit 0
