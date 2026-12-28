"""
Tests for agents/coordinator.py: the rule sees closed candles only (task-29, ADR-050).

The client is a mock: no network and no sleeping. Kraken's newest candle is still open, and a
candle's timestamp is its start.
"""
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from unittest.mock import MagicMock

from agents.coordinator import CANDLES_TO_FETCH, SignalCoordinator
from agents.risk import SystemState
from data.kraken import SUPPORTED_TIMEFRAMES, Candle

NOON = datetime(2026, 1, 5, 12, tzinfo=timezone.utc)
MINUTE = timedelta(minutes=1)
MICROSECOND = timedelta(microseconds=1)
LENGTHS = {
    "15m": timedelta(minutes=15),
    "1h": timedelta(hours=1),
    "4h": timedelta(hours=4),
    "1d": timedelta(days=1),
}


def _candle(start, close, volume=100, timeframe="15m"):
    close = Decimal(close)
    return Candle(
        symbol="BTC/USD",
        timestamp=start,
        open=close,
        high=close + 1,
        low=close - 1,
        close=close,
        volume=Decimal(volume),
        timeframe=timeframe,
    )


def _series(count=101, newest=NOON, timeframe="15m", newest_volume=100):
    """Oldest first. Closes alternate between 100 and 101, and the newest closes at 101."""
    return [
        _candle(
            newest - back * LENGTHS[timeframe],
            close=100 if back % 2 else 101,
            volume=100 if back else newest_volume,
            timeframe=timeframe,
        )
        for back in reversed(range(count))
    ]


def _client(candles):
    client = MagicMock()
    client.fetch_candles.return_value = candles
    return client


def _state():
    return SystemState(
        total_capital=Decimal("10000"),
        available_capital=Decimal("10000"),
        open_positions=0,
        daily_pnl_pct=0.0,
        kill_switch_active=False,
    )


def _rule_gets(client, **settings):
    """The candles the coordinator hands to the rule."""
    analyst = MagicMock()
    analyst.analyze.return_value = None
    coordinator = SignalCoordinator(_state(), client=client, analyst=analyst, **settings)
    result = coordinator.evaluate_symbol("BTC/USD")
    assert result.error is None
    analyst.analyze.assert_called_once()
    return analyst.analyze.call_args.args[0]


def _signal(candles, now):
    """The signal from the real rule and the real risk gate."""
    coordinator = SignalCoordinator(_state(), client=_client(candles), clock=lambda: now)
    result = coordinator.evaluate_symbol("BTC/USD")
    assert result.error is None
    return result.signal


def _assert_long_from_101(signal):
    assert signal is not None
    assert signal.direction == "long"
    assert signal.entry_price == Decimal("101")
    assert signal.stop_loss == Decimal("99")
    assert signal.take_profit == Decimal("105")


def test_rule_gets_100_candles_without_the_open_one():
    candles = _series()
    client = _client(candles)

    got = _rule_gets(client, clock=lambda: NOON + 7 * MINUTE)

    assert got == candles[:100]
    assert got[-1].timestamp == NOON - 15 * MINUTE
    client.fetch_candles.assert_called_once_with(symbol="BTC/USD", timeframe="15m", limit=101)
    assert CANDLES_TO_FETCH == 100


def test_candle_counts_as_closed_from_the_moment_it_ends():
    candles = _series()
    end = NOON + 15 * MINUTE

    assert _rule_gets(_client(candles), clock=lambda: end - MICROSECOND) == candles[:100]
    assert _rule_gets(_client(candles), clock=lambda: end) == candles[1:]


def test_candles_to_fetch_counts_closed_candles():
    candles = _series(count=51)
    client = _client(candles)

    got = _rule_gets(client, candles_to_fetch=50, clock=lambda: NOON)

    assert got == candles[:50]
    client.fetch_candles.assert_called_once_with(symbol="BTC/USD", timeframe="15m", limit=51)


def test_clock_is_read_before_the_request():
    candles = _series()
    now = [NOON + timedelta(minutes=14, seconds=59)]
    client = MagicMock()

    def fetch(**_):
        now[0] += timedelta(seconds=2)      # the newest candle ends while the request runs
        return candles

    client.fetch_candles.side_effect = fetch

    assert _rule_gets(client, clock=lambda: now[0]) == candles[:100]


def test_every_supported_timeframe_has_its_own_length():
    assert list(LENGTHS) == SUPPORTED_TIMEFRAMES
    for timeframe, length in LENGTHS.items():
        candles = _series(timeframe=timeframe)
        end = NOON + length

        before = _rule_gets(
            _client(candles), timeframe=timeframe, clock=lambda: end - MICROSECOND
        )
        after = _rule_gets(_client(candles), timeframe=timeframe, clock=lambda: end)

        assert before == candles[:100], timeframe
        assert after == candles[1:], timeframe


def test_open_candle_cannot_signal_until_it_closes():
    candles = _series(newest_volume=300)

    assert _signal(candles, now=NOON + 7 * MINUTE) is None
    _assert_long_from_101(_signal(candles, now=NOON + 15 * MINUTE))


def test_open_candle_does_not_hide_the_signal_before_it():
    closed = _series(count=100, newest=NOON - 15 * MINUTE, newest_volume=300)
    just_opened = _candle(NOON, close=101, volume=1)

    signal = _signal([*closed, just_opened], now=NOON + timedelta(seconds=5))

    _assert_long_from_101(signal)


def test_default_clock_is_the_current_utc_time():
    candles = _series(newest=datetime.now(timezone.utc) - MINUTE)

    assert _rule_gets(_client(candles)) == candles[:100]


def test_timeframe_without_a_length_is_an_error_result():
    analyst = MagicMock()
    coordinator = SignalCoordinator(
        _state(),
        client=_client(_series()),
        analyst=analyst,
        timeframe="2h",
        clock=lambda: NOON,
    )

    result = coordinator.evaluate_symbol("BTC/USD")

    assert "Candle fetch failed" in result.error
    analyst.analyze.assert_not_called()
