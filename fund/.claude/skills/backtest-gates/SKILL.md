---
name: backtest-gates
description: Runs the seven validation gates on a strategy file and writes a verdict. Use before any strategy enters the registry.
---
1. Run the strategy only through `research/backtest.py` (`backtest_portfolio`). No strategy brings its own backtester.
2. Compute every statistic in Table IV with `research/gates.py`, taking N from the count of files in `journal/trials/`.
3. Write `journal/trials/<id>.json` with each gate, its value, and PASS or FAIL. Approve only if all seven pass.

Command: `.venv/bin/python -m research.run_research` (add `--no-refresh` to skip the download).
