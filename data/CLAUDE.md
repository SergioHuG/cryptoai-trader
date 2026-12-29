# Data Module — Claude Code Context

## Purpose
All data ingestion and historical fetching lives here.
Nothing outside this module talks directly to Kraken.

## Files
| File | Responsibility |
|---|---|
| `kraken.py` | CCXT Kraken Pro integration — single source of truth for exchange communication |
| `historical.py` | Historical OHLCV data fetching for backtesting |
| `kraken_trades.py` | Reads Kraken's downloadable trade files for the S3 bars (ADR-060). The files stay outside the repo |
| `dollar_bars.py` | Builds and stores the S3 dollar bars, 24 a day on average (ADR-060). Replaces `bars.py`, which is kept until a cleanup task |

## Critical Rules
- CCXT is the only library that talks to Kraken — never use raw requests to Kraken API
- All API keys come from `os.getenv()` — never hardcoded
- Historical data fetching respects Kraken rate limits — always add delays between paginated requests
- Data is always validated with Pydantic before leaving this module. Exception: trade files have too many
  rows for that, so `kraken_trades.py` checks them in bulk

## Assets (Phase 1)
- BTC/USD
- ETH/USD
- Timeframe: 15-minute candles

## Data Schema (OHLCV)
```python
class Candle(BaseModel):
    symbol: str
    timestamp: datetime
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal
    timeframe: str
```

## Testing Requirements
- Kraken integration tests use recorded responses (VCR cassettes or mocked CCXT)
- Never make real API calls in unit tests
- Historical fetcher must be tested with pagination edge cases
