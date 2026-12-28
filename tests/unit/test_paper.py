"""
Tests for execution/paper.py: the rules for simulated fills (task-31, ADR-070).

"Candle n" starts n quarter-hours after noon. The usual trade opens at 12:01, inside candle 0.
"""
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from itertools import product

import pytest

from agents.risk import ROUND_TRIP_COST, RiskGate, SystemState
from data.kraken import Candle

NOON = datetime(2026, 1, 5, 12, tzinfo=timezone.utc)
QUARTER = timedelta(minutes=15)
STOP_FILL = "48975.5"           # 49,000 less 0.05% slippage
TARGET_FILL = "51974"           # 52,000 less 0.05% slippage


def _paper():
    import execution.paper as paper

    return paper


def _trade(**changes):
    values = {
        "entry_price": "50000",
        "stop_loss": "49000",
        "take_profit": "52000",
        "size": "0.05",
        **changes,
    }
    opened_at = values.pop("opened_at", NOON + timedelta(minutes=1))
    return _paper().OpenTrade(
        **{name: Decimal(value) for name, value in values.items()}, opened_at=opened_at
    )


def _candle(n, open="50000", high="50100", low="49900", close="50000"):
    return Candle(
        symbol="BTC/USD",
        timestamp=NOON + n * QUARTER,
        open=Decimal(open),
        high=Decimal(high),
        low=Decimal(low),
        close=Decimal(close),
        volume=Decimal("1"),
        timeframe="15m",
    )


def _stop(price, candle):
    """The exit at the stop, shown by the given candle."""
    paper = _paper()
    return paper.Exit(Decimal(price), paper.ExitReason.STOP, NOON + (candle + 1) * QUARTER)


def _target(price, candle):
    """The exit at the target, shown by the given candle."""
    paper = _paper()
    return paper.Exit(Decimal(price), paper.ExitReason.TARGET, NOON + (candle + 1) * QUARTER)


def test_costs_match_the_risk_gate():
    paper = _paper()
    assert paper.FEE == Decimal("0.006")
    assert paper.SLIPPAGE == Decimal("0.0005")
    assert 2 * (paper.FEE + paper.SLIPPAGE) == ROUND_TRIP_COST


def test_entry_fills_above_the_ask():
    paper = _paper()
    assert paper.fill_entry(Decimal("50000")) == Decimal("50025")
    assert paper.fill_entry(Decimal("0.12345678")) == Decimal("0.12351851")


def test_exits_worked_by_hand():
    find_exit = _paper().find_exit
    trade = _trade()
    cases = [
        ({"high": "52000"}, _target(TARGET_FILL, 1)),
        ({"low": "49000"}, _stop(STOP_FILL, 1)),
        ({"high": "52000", "low": "49000"}, _stop(STOP_FILL, 1)),
        ({"open": "48500", "low": "48400"}, _stop("48475.75", 1)),
        ({"open": "52500", "high": "52600", "low": "52400"}, _target(TARGET_FILL, 1)),
        ({"open": "52500", "high": "52600", "low": "48900"}, _stop(STOP_FILL, 1)),
        ({"high": "51999.99", "low": "49000.01"}, None),
    ]
    for prices, expected in cases:
        assert find_exit(trade, [_candle(1, **prices)]) == expected, prices
    assert find_exit(trade, []) is None


def test_the_first_exit_counts():
    find_exit = _paper().find_exit
    falls = _candle(3, low="48900")

    candles = [_candle(1), _candle(2, high="52100"), falls]
    assert find_exit(_trade(), candles) == _target(TARGET_FILL, 2)
    assert find_exit(_trade(), [_candle(1), falls]) == _stop(STOP_FILL, 3)


def test_only_the_stop_counts_in_the_candle_a_trade_opens_in():
    find_exit = _paper().find_exit
    trade = _trade()
    rises = _candle(0, high="52500")

    assert find_exit(trade, [_candle(0, open="48500", low="48400")]) == _stop(STOP_FILL, 0)
    assert find_exit(trade, [rises]) is None
    candles = [rises, _candle(1, open="52300", high="52400")]
    assert find_exit(trade, candles) == _target(TARGET_FILL, 1)


def test_candles_before_and_after_the_moment_of_opening():
    find_exit = _paper().find_exit
    trade = _trade(opened_at=NOON + QUARTER)

    assert find_exit(trade, [_candle(0, high="52500", low="48000")]) is None
    assert find_exit(trade, [_candle(1, high="52500")]) == _target(TARGET_FILL, 1)


def test_unverified_close():
    paper = _paper()
    result = paper.close_unverified(Decimal("50000.00000001"), NOON)
    assert result == paper.Exit(Decimal("49975"), paper.ExitReason.UNVERIFIED, NOON)
    assert result.reason.value == "closed_unverified"


def test_money_worked_by_hand():
    paper = _paper()
    trade = _trade()
    assert paper.cost_to_open(trade) == Decimal("2515")
    assert paper.proceeds(trade, Decimal(TARGET_FILL)) == Decimal("2583.1078")
    assert paper.proceeds(trade, Decimal(STOP_FILL)) == Decimal("2434.08235")

    tiny = _trade(size="0.00000003", entry_price="50000.01")
    assert paper.cost_to_open(tiny) == Decimal("0.00150901")
    assert paper.proceeds(tiny, Decimal("50000.01")) == Decimal("0.00149100")


def test_a_stop_never_costs_more_than_the_risk_gate_allows():
    paper = _paper()
    capital = Decimal("10000")
    state = SystemState(
        total_capital=capital, available_capital=capital, open_positions=0, daily_pnl_pct=0.0
    )
    for ask, distance in product(("97000.1", "2212.37"), ("0.002", "0.0172", "0.05", "0.3")):
        mix = (ask, distance)
        entry = paper.fill_entry(Decimal(ask))
        stop = (entry * (1 - Decimal(distance))).quantize(Decimal("0.01"))
        target = entry + 2 * (entry - stop)
        sized = RiskGate().validate(
            {
                "direction": "long",
                "entry_price": entry,
                "stop_loss": stop,
                "take_profit": target,
            },
            state,
        )
        assert sized.approved is True, mix
        trade = _trade(
            entry_price=entry, stop_loss=stop, take_profit=target, size=sized.position_size
        )

        found = paper.find_exit(trade, [_candle(1, open=ask, high=ask, low=stop, close=stop)])
        assert found.reason is paper.ExitReason.STOP, mix
        loss = paper.cost_to_open(trade) - paper.proceeds(trade, found.price)

        assert 0 < loss <= sized.risk_amount, mix
        assert loss <= 100, mix
        assert paper.cost_to_open(trade) <= capital / 3, mix


def test_impossible_trades_raise():
    for changes in (
        {"stop_loss": "50000"},
        {"take_profit": "50000"},
        {"stop_loss": "51000", "take_profit": "48000"},     # a short
        {"size": "0"},
    ):
        with pytest.raises(ValueError, match="stop < entry < target"):
            _trade(**changes)
