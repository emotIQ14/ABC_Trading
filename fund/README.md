# ABC Fund — bot de trading (paper; IBKR en sombra o real con tres cerrojos)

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

## Conexión a IBKR (sombra primero, real solo con tu firma)

`engine/ibkr_broker.py` usa los mismos objetivos que el paper, pero sobre tu cuenta de IBKR: su
patrimonio (NetLiquidation), sus precios y participaciones enteras de los UCITS de
`config/instruments.toml` (MSCI World, Treasury 7-10, oro físico, materias primas; resueltos por ISIN).
El paper sigue corriendo en paralelo.

Tres cerrojos; si falta cualquiera, el modo baja a uno más seguro:

1. `broker = "shadow"` o `"live"` en `config/engine.toml` (sin la línea: paper).
2. En `~/.abc_fund.env`: `IBKR_HOST=127.0.0.1`, `IBKR_PORT=4002` (Gateway paper; 4001 real),
   `IBKR_CLIENT_ID=17`, `IBKR_ACCOUNT=<tu número de cuenta>`. Sin ellas: paper.
3. Solo para real: un fichero `LIVE_APPROVED` en `~/ABC/fund/` que escribes tú:
   ```
   approved_on = 2027-01-31
   account = "U1234567"
   max_capital_eur = 3000
   start_at_eur = 2000
   ```
   El bot no compra nada hasta que la cuenta llega una vez a `start_at_eur`. Si el fichero falta, la cuenta no coincide, la fecha es futura o el patrimonio supera el tope en más de un
   10%, el bot corre en sombra.

Modo sombra: el código bloquea cualquier envío o cancelación de órdenes (el cerrojo del lado de IBKR es la casilla «Read-Only API» de Gateway, déjala marcada), concilia posiciones
y escribe en `journal/ibkr_orders.jsonl` las órdenes que habría enviado. Modo real: órdenes
limitadas DAY a ±0,5% del último cierre, solo acciones enteras, etiqueta `abcfund`; todas pasan el
control pre-trade. Bloqueos propios: caída diaria −2%, drawdown −15% (liquida), datos viejos,
posiciones que el bot no gestiona, sin estrategia activa. `KILL` cancela todas las órdenes abiertas
en IBKR (`reqGlobalCancel`), también desde el monitor.

Los ingresos y retiradas no cuentan como ganancia ni pérdida: la caída máxima se mide sobre un índice
de rentabilidad. `research/small_account.py` simula cuentas pequeñas (participaciones enteras, 1,25 €
mínimo por orden).

Con Gateway abierto y dentro de la cuenta real, `./ops/activar_sombra.sh` hace los pasos 4 y 5: elige
la cuenta sin posiciones, te la enseña, pide confirmación y despliega en sombra (nunca en real).

Puesta en marcha:
1. Instala IB Gateway (versión estable) desde la web de IBKR y entra con tu cuenta **paper** de IBKR.
2. En Gateway: Configure → API → Settings: activa la API, puerto 4002, «Allow connections from
   localhost only», y deja desmarcado «Read-Only API» solo cuando vayas a real.
3. Crea en IBKR un segundo usuario para la API (IBKR permite una sola sesión por usuario: si entras
   en la app con el mismo, el bot se desconecta).
4. Añade las cuatro variables a `~/.abc_fund.env` y `broker = "shadow"` a `config/engine.toml` del
   repo; luego `./ops/deploy.sh`.
5. Comprueba: `~/ABC/fund/.venv/bin/python ~/ABC/fund/engine/ibkr_broker.py --check` (solo lectura).
6. Gateway debe estar abierto a las 01:30 (hora del motor). Pide 2FA una vez por semana.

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

## La mesa de trading (`/mesa`)

Agentes que opinan sobre un activo y un código que apunta lo que dijeron y lo puntúa después. Idea tomada de
[crypto-claude-desk](https://github.com/hugoguerrap/crypto-claude-desk) (MIT), sin copiar su código y con tres cambios: solo usa el universo y los
datos validados del fondo, el código puede vetar al agente que decide, y también se puntúan las operaciones rechazadas.

Abre Claude Code en `~/ABC/fund` y escribe `/mesa BTC-USD` (mesa completa) o `/mesa` (repaso diario).

| Paso | Quién | Qué deja en `journal/desk/` |
|---|---|---|
| Datos | `desk/snapshot.py` (sin IA) | tendencia, volatilidad, movimientos raros, tres repartos de la cartera piloto |
| Lectura | `market-monitor`, `technical-analyst`, `news-analyst` | un informe cada uno |
| Riesgo | `risk-officer` | qué puede salir mal |
| Decisión | `portfolio-manager` | EJECUTAR, ESPERAR o RECHAZAR, con una probabilidad |
| Control | `desk/ledger.py` (sin IA) | veto o tamaño en papel, y registro |
| Cierre | `desk/ledger.py score` y `learning-agent` | marcador y lecciones |

El brief de las 07:00 calcula los datos, puntúa lo cerrado y añade el bloque `desk`. Ajustes en `config/desk.toml`.
**No envía órdenes**, ni en papel ni a IBKR: el motor no lee nada de la mesa. Con menos de 30 operaciones cerradas el
marcador dice «Demasiado pronto».

### Las 4 reglas del post que inspiró la mesa: no ganan

El post enseña 11 operaciones ganadoras seguidas en 45 horas a 20x. `python -m research.intraday_rules --end 2026-12`
aplica sus reglas a las velas de 1 minuto de Binance de ADA, ENA y WLD (mayo de 2024 a 26-12-2026):

| | Resultado |
|---|---|
| Operaciones | 5.560 |
| Aciertos | 37,5 % (lanzando una moneda con ese stop y objetivo: 37,5 %) |
| Aciertos necesarios para cubrir comisiones | 40 % (49,6 % si se reinvierte todo a 20x) |
| Resultado medio por operación | −0,10 % de la posición, t = −3,9 |
| Haciendo lo contrario | −0,11 % |
| Operaciones hasta perder el 90 % a 20x | 13 |
| Puntos de partida con 11 aciertos seguidos | 1 de 109.699 |

Los 9 pares de ventana y volumen probados pierden. La operación de ADA del 22-12 que cita el post sí coincide con los datos.
Supuestos: comisión de 0,05 % por lado, sin slippage ni funding, una posición a la vez.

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
