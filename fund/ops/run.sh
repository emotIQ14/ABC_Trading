#!/bin/bash
# Entry point for launchd jobs: ops/run.sh engine|monitor|brief|research
set -u
cd "$(dirname "$0")/.." || exit 1
[ -f "$HOME/.abc_fund.env" ] && set -a && . "$HOME/.abc_fund.env" && set +a
PY=.venv/bin/python
mkdir -p journal
case "${1:-}" in
  engine)   $PY engine/run_engine.py ;;
  monitor)  $PY ops/monitor.py ;;
  brief)    $PY -m desk.snapshot; $PY -m desk.ledger score; $PY ops/brief.py ;;
  research) $PY -m research.run_research ;;
  *) echo "usage: $0 engine|monitor|brief|research"; exit 64 ;;
esac >> "journal/launchd-${1}.log" 2>&1
