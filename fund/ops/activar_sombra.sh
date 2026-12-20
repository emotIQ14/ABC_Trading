#!/bin/bash
# Run by the operator. Connects to IB Gateway, proposes the account that holds no positions, and after a
# yes writes ~/.abc_fund.env, sets broker = "shadow" and deploys. It never turns on live trading.
set -eu
cd "$(dirname "$0")/.."
PORT="${1:-4001}"
PY="$HOME/ABC/fund/.venv/bin/python"
CFG=config/engine.toml
if grep -qE '^broker *= *"live"' "$CFG"; then echo "engine.toml ya está en live; no toco nada."; exit 1; fi
ACCOUNT="$("$PY" - "$PORT" <<'PYEOF'
import logging, sys
from ib_async import IB
logging.getLogger("ib_async").setLevel(logging.CRITICAL)
ib = IB()
try:
    ib.connect("127.0.0.1", int(sys.argv[1]), clientId=18, readonly=True, timeout=20)
except Exception:
    sys.exit("No hay conexión con IB Gateway: ábrelo y entra primero.")
empty = []
for a in ib.managedAccounts():
    eq = next((f"{v.value} {v.currency}" for v in ib.accountSummary(a) if v.tag == "NetLiquidation"), "?")
    pos = [p for p in ib.positions(a) if p.position]
    print(f"  cuenta {a}: {eq}, {len(pos)} posiciones", file=sys.stderr)
    if not pos:
        empty.append(a)
ib.disconnect()
if len(empty) != 1:
    sys.exit("Necesito exactamente una cuenta sin posiciones; no elijo por ti.")
print(empty[0])
PYEOF
)"
printf 'El bot usará SOLO la cuenta %s, en sombra (sin enviar órdenes). ¿Seguir? (s/n) ' "$ACCOUNT"
read -r ok
[ "$ok" = "s" ] || { echo "Cancelado, no he cambiado nada."; exit 1; }
ENVF="$HOME/.abc_fund.env"
touch "$ENVF" && chmod 600 "$ENVF"
REST="$(grep -v '^IBKR_' "$ENVF" || true)"
{ [ -z "$REST" ] || echo "$REST"
  printf 'IBKR_HOST=127.0.0.1\nIBKR_PORT=%s\nIBKR_CLIENT_ID=17\nIBKR_ACCOUNT=%s\n' "$PORT" "$ACCOUNT"; } > "$ENVF"
grep -qE '^broker *=' "$CFG" && sed -i '' -E 's/^broker *=.*/broker = "shadow"/' "$CFG" || echo 'broker = "shadow"' >> "$CFG"
./ops/deploy.sh
cd "$HOME/ABC/fund" && ./ops/run.sh engine && set -a && . "$ENVF" && set +a && "$PY" engine/ibkr_broker.py --check
