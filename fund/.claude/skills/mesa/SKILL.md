---
name: mesa
description: Reúne la mesa de trading sobre un activo del fondo y registra una decisión en papel. Uso, /mesa BTC-USD, o /mesa sin activo para el repaso diario.
---
Todo es en papel. La mesa opina y se puntúa; no envía órdenes ni toca el motor, `registry/`, `risk/` o IBKR.

**Sin activo (repaso diario):**
1. `.venv/bin/python -m desk.snapshot` y `.venv/bin/python -m desk.ledger score`.
2. Si hay operaciones cerradas sin entrada en `journal/desk/lecciones.md`, lanza `learning-agent`.
3. Resume en 10 líneas: movimientos raros, operaciones abiertas, marcador y qué activo merece una mesa completa, si alguno.

**Con activo ($ARGUMENTS):** usa el símbolo del fondo (BTC es `BTC-USD`). `<fecha>` es la fecha UTC.
1. `.venv/bin/python -m desk.snapshot` y `.venv/bin/python -m desk.ledger score`. Si el activo sale en `sin_datos`, para y dilo.
2. Lanza en paralelo `market-monitor`, `technical-analyst` y `news-analyst`. Guarda cada respuesta en `journal/desk/<fecha>/<activo>/` (`mercado.md`, `tecnico.md`, `noticias.md`).
3. Lanza `risk-officer` con esos informes, `state/heartbeat.json` y `config/desk.toml`: qué puede salir mal, correlación con lo ya abierto y límites cercanos. Guárdalo en `riesgo.md`.
4. Lanza `portfolio-manager`. Escribe `decision.json`.
5. `.venv/bin/python -m desk.ledger add journal/desk/<fecha>/<activo>/decision.json`. Si el código veta, el veto es definitivo: no cambies los números para esquivarlo.
6. Enseña a Ander la decisión final, el tamaño en papel, el mejor argumento en contra y los vetos.
