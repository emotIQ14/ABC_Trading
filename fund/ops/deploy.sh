#!/bin/bash
# Copies the code to ~/ABC/fund (outside ~/Documents, which macOS blocks for launchd jobs),
# builds its Python env and installs the launchd jobs there. Data, journal, state and
# registry live only in the runtime copy and are never overwritten by a deploy.
set -eu
SRC="$(cd "$(dirname "$0")/.." && pwd)"
DST="${ABC_FUND_HOME:-$HOME/ABC/fund}"
mkdir -p "$DST"
rsync -a --delete \
  --exclude .venv --exclude data/ --exclude journal/ --exclude state/ --exclude registry/ \
  --exclude KILL --exclude LIVE_APPROVED --exclude __pycache__ --exclude .pytest_cache \
  "$SRC/" "$DST/"
chmod u+w "$DST/risk/limits.toml" 2>/dev/null || true
cp "$SRC/risk/limits.toml" "$DST/risk/limits.toml" && chmod 444 "$DST/risk/limits.toml"
mkdir -p "$DST"/{data/raw,data/quarantine,journal/trials,journal/briefs,state,registry}
UV="$(command -v uv || echo "$HOME/.local/bin/uv")"
[ -x "$DST/.venv/bin/python" ] || "$UV" venv -q -p 3.11 "$DST/.venv"
"$UV" pip install -q -p "$DST/.venv/bin/python" -r "$SRC/requirements.txt"
"$DST/ops/install_launchd.sh"
echo "deployed to $DST"
