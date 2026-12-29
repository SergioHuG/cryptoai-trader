"""
Tests for the sides of a trade in agents/risk.py (task-39, ADR-006, ADR-070).

The stop and the target have to be on the right side of the entry. Each case lists the entry,
the stop and the target, in that order.
"""
from decimal import Decimal

from agents.risk import RejectionReason, RiskGate, SystemState


def _validate(direction, entry, stop, target, daily_pnl_pct=0.0, kill_switch_active=False):
    return RiskGate().validate(
        {
            "direction": direction,
            "entry_price": Decimal(entry),
            "stop_loss": Decimal(stop),
            "take_profit": Decimal(target),
        },
        SystemState(
            total_capital=Decimal("10000"),
            available_capital=Decimal("10000"),
            open_positions=0,
            daily_pnl_pct=daily_pnl_pct,
            kill_switch_active=kill_switch_active,
        ),
    )


def _assert_rejected(direction, *prices):
    result = _validate(direction, *prices)
    assert result.approved is False, (direction, prices)
    assert result.rejection_reason == RejectionReason.INVALID_SIGNAL, (direction, prices)
    assert result.position_size is None, (direction, prices)


def test_a_long_with_a_price_on_the_wrong_side_is_rejected():
    for prices in (
        ("48900", "49000", "52000"),        # the price fell through the stop
        ("49000", "49000", "52000"),        # exactly at the stop
        ("52100", "49000", "52000"),        # past the target
        ("52000", "49000", "52000"),        # exactly at the target
        ("50000", "51000", "48000"),        # a short's prices
        ("50000", "49000", "48000"),
        ("50000", "51000", "52000"),
    ):
        _assert_rejected("long", *prices)


def test_a_short_with_a_price_on_the_wrong_side_is_rejected():
    for prices in (
        ("51100", "51000", "48000"),        # the price rose through the stop
        ("51000", "51000", "48000"),        # exactly at the stop
        ("47900", "51000", "48000"),        # past the target
        ("48000", "51000", "48000"),        # exactly at the target
        ("50000", "49000", "52000"),        # a long's prices
        ("50000", "49000", "48000"),
        ("50000", "51000", "52000"),
    ):
        _assert_rejected("short", *prices)


def test_an_unknown_direction_is_rejected():
    for direction in ("LONG", "buy", "flat"):
        _assert_rejected(direction, "50000", "49000", "52000")


def test_the_message_names_the_trade():
    message = _validate("long", "48900", "49000", "52000").rejection_message
    for part in ("long", "48900", "49000", "52000"):
        assert part in message, part


def test_prices_in_order_are_sized_as_before():
    for direction, *prices in (
        ("long", "50000", "48500", "53000"),
        ("short", "50000", "51500", "47000"),
    ):
        result = _validate(direction, *prices)
        assert result.approved is True, direction
        assert result.position_size == Decimal("0.04651162"), direction

    assert _validate("long", "49000.01", "49000", "52000").approved is True


def test_a_halt_says_when_trading_resumes():
    trade = ("long", "50000", "48500", "53000")

    result = _validate(*trade, kill_switch_active=True)
    assert result.rejection_reason == RejectionReason.KILL_SWITCH_ACTIVE
    assert "00:00 UTC" in result.rejection_message
    assert "Manual" not in result.rejection_message

    # The loss has just reached the limit (Sergio's instruction of 2026-12-29, not in the spec)
    result = _validate(*trade, daily_pnl_pct=-0.05)
    assert result.rejection_reason == RejectionReason.KILL_SWITCH_ACTIVE
    assert "00:00 UTC" in result.rejection_message
