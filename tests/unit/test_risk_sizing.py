"""
Tests for the position size in agents/risk.py (task-30, ADR-006).

A trade is sized by what it can lose at its stop, costs included. It never takes more than a
third of equity, or more than the cash.
"""
from decimal import Decimal
from itertools import product

import agents.risk as risk
from agents.risk import RejectionReason, RiskGate, SystemState

EQUITY = Decimal("10000")
ENTRY = Decimal("50000")
MONEY_PER_BTC = Decimal("50325")        # the entry price plus half of the 1.3% cost
UNIT = Decimal("0.00000001")
CENT = Decimal("0.01")


def _validate(stop, entry=ENTRY, equity=EQUITY, cash=None, open_positions=0):
    """The target is twice as far from the entry as the stop. Cash is equal to equity by default."""
    stop = Decimal(stop)
    signal = {
        "direction": "long" if stop < entry else "short",
        "entry_price": entry,
        "stop_loss": stop,
        "take_profit": entry + 2 * (entry - stop),
    }
    state = SystemState(
        total_capital=Decimal(equity),
        available_capital=Decimal(equity if cash is None else cash),
        open_positions=open_positions,
        daily_pnl_pct=0.0,
    )
    return RiskGate().validate(signal, state)


def test_new_limits_are_the_approved_ones():
    from research.s3_run import BACKTEST

    assert risk.MAX_POSITION_FRACTION == Decimal(1) / Decimal(3)
    assert risk.ROUND_TRIP_COST == Decimal("0.013")
    assert float(risk.ROUND_TRIP_COST) == BACKTEST.round_trip_cost


def test_sizes_worked_by_hand():
    cases = [
        ("49750", "0.06623613", "59.61"),       # a third of equity: 3,333.33 / 50,325
        ("48500", "0.04651162", "100.00"),      # the loss: 100 / 2,150
        ("47500", "0.03174603", "100.00"),      # the loss: 100 / 3,150
        ("51500", "0.04651162", "100.00"),      # a short, the same as 48,500
    ]
    for stop, size, loss in cases:
        result = _validate(stop)
        assert result.approved is True, stop
        assert result.position_size == Decimal(size), stop
        assert result.risk_amount == Decimal(loss), stop


def test_cash_limits_the_size():
    result = _validate("49750", cash="1000")
    assert result.approved is True
    assert result.position_size == Decimal("0.01987083")
    assert result.risk_amount == Decimal("17.88")

    result = _validate("49750", equity="11000", cash="3300")
    assert result.approved is True
    assert result.position_size == Decimal("0.06557377")


def test_no_cash_rejects():
    for cash in ("0", "-25", "0.0001"):         # the last one rounds down to zero
        result = _validate("49750", cash=cash)
        assert result.approved is False, cash
        assert result.rejection_reason == RejectionReason.INSUFFICIENT_CAPITAL, cash
        assert result.position_size is None, cash


def test_three_positions_fit_without_leverage():
    cash = EQUITY
    for open_positions in range(3):
        result = _validate("49750", cash=cash, open_positions=open_positions)
        assert result.approved is True, open_positions
        assert result.position_size == Decimal("0.06623613"), open_positions
        cash -= result.position_size * MONEY_PER_BTC
    assert 0 <= cash <= CENT


def test_size_is_the_largest_that_meets_every_limit():
    cost = Decimal("0.013")
    equities = [Decimal("10000"), Decimal("7213.57")]
    cashes = [None, Decimal("2999.99"), Decimal("150.5")]       # None: equal to equity
    entries = [Decimal("97000.1"), Decimal("2212.37")]
    distances = ["-0.1", "-0.03", "-0.002", "0.004", "0.017", "0.0173", "0.06"]
    deciding = set()

    for equity, cash, entry, distance in product(equities, cashes, entries, distances):
        mix = (equity, cash, entry, distance)
        stop = entry * (1 - Decimal(distance))
        loss = abs(entry - stop) + entry * cost         # per unit
        money = entry * (1 + cost / 2)                  # per unit
        largest = {
            "loss": equity / 100 / loss,
            "third": equity / 3 / money,
            "cash": (equity if cash is None else cash) / money,
        }

        result = _validate(stop, entry=entry, equity=equity, cash=cash)

        assert result.approved is True, mix
        size = result.position_size
        assert all(size <= limit for limit in largest.values()), mix
        assert any(size + UNIT > limit for limit in largest.values()), mix
        assert result.risk_amount == (size * loss).quantize(CENT), mix
        deciding.add(min(largest, key=largest.get))

    assert deciding == {"loss", "third", "cash"}
