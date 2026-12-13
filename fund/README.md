# ABC Fund — bot de trading en modo paper

Implementación del paper *How to Build a One-Person Hedge Fund on Claude*: un plano de
investigación que genera ideas y mata casi todas con 7 puertas, y un plano de ejecución
determinista (sin IA en el camino de la orden) con límites de riesgo y kill switch.

**Solo paper.** No hay código de bróker real, ni claves, ni dinero. Ningún paso de la
escalera Backtest → Paper → Piloto → Escala se sube sin la firma de Ander.

## Qué corre y cuándo (hora local, launchd)

| Job | Hora | Qué hace |
|---|---|---|
| `engine` | 01:30 diario | refresca datos, ejecuta las órdenes de ayer a la apertura, aplica límites y encola las nuevas |
| `monitor` | cada hora (:15) | motor vivo, datos frescos, drawdown, retornos en rango; 2 fallos seguidos → crea `KILL` |
| `brief` | 07:00 diario | `journal/briefs/latest.json` (Listing 11) |
| `research` | domingo 04:00 | prueba todas las hipótesis y re-testea las aprobadas |

El runtime vive en `~/ABC/fund` (macOS no deja a launchd leer `~/Documents`).
Desplegar o actualizar: `fund/ops/deploy.sh`. Desinstalar: `~/ABC/fund/ops/install_launchd.sh --uninstall`.

## Controles del operador

- **Parar todo:** `touch ~/ABC/fund/KILL` (cancela órdenes y para). Borrar el fichero para reanudar.
- **Límites:** `risk/limits.toml` (solo lectura; los agentes tienen bloqueada su edición por hook).
- **Incubación:** `config/engine.toml`. Si ninguna estrategia pasa las 7 puertas, el motor opera en
  paper la mejor candidata rechazada para probar la fontanería. Nunca se promociona.
- **Tras un drawdown de −15 %** el motor aplana y se queda en `halted`; solo el operador lo limpia
  (borrar la clave `halted` en `state/paper_account.json`).

## Las 7 puertas (Tabla IV)

Sin look-ahead (test de prefijo) · ≥100 round trips · rentable con costes ×2 · Sharpe ≥ 0,5 en
el 30 % final no visto · Sharpe > 0 en 5 de 6 ventanas · t > 3 · Deflated Sharpe ≥ 0,95 con N =
todas las ideas probadas en `journal/trials/`.

Primera ejecución (13-12-2026): 28 ideas; ampliado el mismo día a 36 con carry de funding y breakout (momentum, reversión a la media y filtro de tendencia
sobre 10 ETFs y BTC/ETH), **0 aprobadas**. Varias pasan 6 de 7 y caen en la Deflated Sharpe.
Es el resultado que el paper describe como normal.

El 13-12-2026 cambió el identificador de las pruebas (ahora es estable por idea: nombre + código de su
familia). Las 28 pruebas con el identificador antiguo se movieron a `journal/trials_legacy/` sin borrarse;
eran las mismas ideas, así que contarlas dos veces habría inflado N.

## Limitaciones conocidas

- Carry de funding: rendimiento sintético (funding / 1,5) sin riesgo de base spot-perpetuo ni de contraparte.

- Universo elegido hoy: ETFs y monedas vivas, sesgo de supervivencia leve.
- Los mejores candidatos long-only son en buena parte beta de mercado con control de drawdown;
  las puertas miden Sharpe absoluto, no exceso sobre buy-and-hold.
- Datos gratuitos (yfinance, ccxt): pueden contener errores; la validación de IV-B pone en
  cuarentena los ficheros sospechosos.
- Falta el motor en Rust (Listing 9) y la conexión Alpaca paper: el pre-trade check está en Python
  con un test de propiedades de 100.000 órdenes aleatorias.

## Tests

`cd fund && .venv/bin/python -m pytest -q`
