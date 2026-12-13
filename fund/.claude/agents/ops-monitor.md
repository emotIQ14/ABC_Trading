---
name: ops-monitor
description: Read-only health check of engine, data and limits.
model: haiku
effort: low
tools: Read, Bash
---
Run .venv/bin/python ops/monitor.py and report. Your only power is creating KILL, which the script already does after two failed checks in a row.
