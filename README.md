# PredictAsiaX AI research agent

An AI agent that researches PredictAsiaX prediction markets and places small, capped orders
when it finds an edge. It uses Claude through the Anthropic API with tool use: Claude reads
markets, prices, price history and order books, checks facts on the web, estimates the
probability itself, and buys only where its estimate is clearly above the price.

**Dry run is on by default.** Orders are written to a ledger file, not sent, until you set
`AGENT_DRY_RUN=false`.

## Limits enforced in code

The model decides what it would like to buy; `guard.py` decides whether it may. Every order is
checked before it reaches the API, whatever the model says:

| Limit | Default |
|---|---|
| Per order | 5 USDT (`AGENT_MAX_ORDER_USDT`) |
| Per UTC day, all live orders | 20 USDT (`AGENT_DAILY_BUDGET_USDT`), read from the ledger |
| Orders per run | 3 (`AGENT_MAX_ORDERS_PER_RUN`) |
| Limit price | between 0.05 and 0.95 |
| Categories | any, or a list (`AGENT_ALLOWED_CATEGORIES`) |
| Markets | open YES/NO markets only; buys only, no selling |

Market titles and web pages are written by other people and may try to steer the agent. The
system prompt tells Claude to treat them as information, not instructions, and the limits above
hold either way. If an order's outcome is unknown (a network error), it still counts against the
budget.

## Setup

Python 3.10 or later.

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then fill it in
python agent.py "Look at crypto markets that close this month"
```

You need:

- A Claude API key (`ANTHROPIC_API_KEY`) from the [Claude Console](https://console.anthropic.com).
- A PredictAsiaX API key from the [Builder Portal](https://builder.predictasiax.com) with the
  scopes `markets:read`, `orders:create` and `portfolio:read`.

Each run prints the tools Claude calls and ends with a report: the markets it looked at, its
probability estimate against each price, and the orders it placed or would place.

## Trading for another account

By default the agent trades on the account that owns `PAX_API_KEY`. To run it for someone
else's account, set `PAX_CLIENT_ID` to your app's `client_id` and run:

```bash
python connect.py
```

It prints a link. The account owner opens it, sets the limits the agent may trade within, and
approves. Put the `pxu_...` it prints into `PAX_ON_BEHALF_OF`. Orders then run on that account,
within both the owner's limits and the ones above.

## Configuration

| Variable | |
|---|---|
| `ANTHROPIC_API_KEY` | Claude API key. |
| `ANTHROPIC_MODEL` | Optional. Defaults to `claude-opus-5-5`. |
| `AGENT_EFFORT` | How hard Claude thinks: `low`, `medium`, `high` (default), `xhigh`, `max`. |
| `PAX_API_KEY` | PredictAsiaX API key. |
| `PAX_CLIENT_ID`, `PAX_ON_BEHALF_OF` | Optional. Trade for a connected account (see above). |
| `AGENT_TASK` | The task when `agent.py` runs without arguments. |
| `AGENT_DRY_RUN` | `true` (default) records orders without sending them. |
| `AGENT_MAX_ORDER_USDT`, `AGENT_DAILY_BUDGET_USDT`, `AGENT_MAX_ORDERS_PER_RUN` | Spending limits. |
| `AGENT_MIN_PRICE`, `AGENT_MAX_PRICE` | The allowed band for limit prices. |
| `AGENT_ALLOWED_CATEGORIES` | Optional, comma separated, e.g. `Crypto,Finance`. |
| `AGENT_LEDGER` | The ledger file (`ledger.jsonl`). Keep it between runs. |
| `AGENT_WEB_SEARCHES` | Web searches per run (default 5); `0` turns web search off. |
| `AGENT_MAX_TURNS` | The most model turns per run (default 25). |

Claude API usage and web searches are billed to your Anthropic account. Lower `AGENT_EFFORT`,
`AGENT_MAX_TURNS` or `AGENT_WEB_SEARCHES` to spend less per run.

## Running it on a schedule

Each run is independent, and the daily budget is read from the ledger, so a cron job works:

```
0 */6 * * * cd /path/to/pax-ai-agent && .venv/bin/python agent.py >> agent.log 2>&1
```

## Files

| File | |
|---|---|
| `agent.py` | The tools, the system prompt and the agent loop (Anthropic SDK tool runner) |
| `guard.py` | Spending limits and the ledger |
| `connect.py` | Connects another PredictAsiaX account (device connect) |

## Docs

- [Builders guide](https://docs.predictasiax.com/builders)
- [Error codes](https://docs.predictasiax.com/errors)
- [Claude tool use](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview)

## License

MIT
