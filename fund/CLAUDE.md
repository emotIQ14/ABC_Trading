# CLAUDE.md — ABC Fund constitution (Listing 6)

## Mission
Find strategies that pass every gate in `.claude/skills/backtest-gates`. Paper trade first.

## Hard rules
- Never place a live order without Ander's written approval in chat. `engine/ibkr_broker.py` sends
  nothing unless all three locks hold: `broker = "live"` in config/engine.toml, the IBKR_* variables in
  ~/.abc_fund.env, and a `LIVE_APPROVED` file that only Ander writes. Never create or edit `LIVE_APPROVED`.
- Never edit `risk/`, `config/engine.toml`, `registry/approved.json` or any `.env` file (the hook blocks it).
- Never ask for API keys; read them from the environment (`~/.abc_fund.env`).
- Every claim cites a file in `data/` or `journal/`.
- Adjust prices for splits and dividends (yfinance `auto_adjust=True`).
- Include delisted symbols in every universe when the data exists; note survivorship when it does not.
- Log every hypothesis, passed or failed, in `journal/trials/`. Never delete a trial: N feeds the deflated Sharpe.
- All timestamps are UTC. Raw files in `data/raw/` are never edited by hand.
- The language model never sits in the order path. It writes, tests and reviews the deterministic code that does.
- The trading desk (`/mesa`, `desk/`) gives paper opinions only. Record every decision with `python -m desk.ledger add`;
  a veto from that code is final. Desk opinions are never evidence for `registry/approved.json`.

## Vocabulary
"approved" = passed all seven gates (Table IV). "incubation" = best rejected candidate run in paper
only to test the plumbing; never promoted.

## Promotion ladder
1 Backtest (all seven gates) → 2 Paper (60 days) → 3 Pilot (1–2% of capital, Ander signs) → 4 Scale.
Demote at a live Sharpe below half the tested one, or a drawdown twice the backtest's.
