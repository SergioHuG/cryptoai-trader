"""
Paper Trading Rules — execution/paper.py

The price a simulated trade opens and closes at, and the money it takes and
returns (ADR-070). The live cycle and the replay after a gap both use these rules.

No order leaves this module. It reads no clock, database or network: it only
gets values and returns values. It handles long trades only (ADR-061).

Every result has 8 decimals, like the database, and is rounded against the trade.
"""
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal, ROUND_DOWN, ROUND_UP
from enum import Enum

from data.kraken import Candle

FEE = Decimal("0.006")              # on entry and again on exit (ADR-061)
SLIPPAGE = Decimal("0.0005")        # on entry and again on exit (ADR-061)
CANDLE_LENGTH = timedelta(minutes=15)

_UNIT = Decimal("0.00000001")


class ExitReason(str, Enum):
    """Why a trade closed. The values are the trade's status in the database."""
    STOP = "closed_sl"
    TARGET = "closed_tp"
    UNVERIFIED = "closed_unverified"


@dataclass(frozen=True)
class OpenTrade:
    """An open long trade."""
    entry_price: Decimal            # the fill, slippage included
    stop_loss: Decimal
    take_profit: Decimal
    size: Decimal
    opened_at: datetime

    def __post_init__(self) -> None:
        if not (self.stop_loss < self.entry_price < self.take_profit and self.size > 0):
            raise ValueError(
                f"A trade needs stop < entry < target and a size above 0, got "
                f"stop {self.stop_loss}, entry {self.entry_price}, "
                f"target {self.take_profit}, size {self.size}."
            )


@dataclass(frozen=True)
class Exit:
    """How a trade closed."""
    price: Decimal                  # the fill, slippage included
    reason: ExitReason
    closed_at: datetime             # when the candle that shows it closed


def fill_entry(ask: Decimal) -> Decimal:
    """The price a trade opens at: the ask plus slippage."""
    return _up(ask * (1 + SLIPPAGE))


def find_exit(trade: OpenTrade, candles: list[Candle]) -> Exit | None:
    """
    The first exit the candles show, or None while the trade stays open.

    Candles are closed 15-minute candles, oldest first. Those that ended at or
    before the trade opened are skipped.

    A candle does not tell in which order its prices came, so it is read
    cautiously:
      - Stop and target both touched: the stop counts.
      - An open below the stop: the trade closes at the open, not at the stop.
      - An open above the target: the trade still closes at the target.
      - The candle the trade opens in: only the stop counts, at the stop's
        price. Its open and its high may be from before the trade.
    """
    for candle in candles:
        end = candle.timestamp + CANDLE_LENGTH
        if end <= trade.opened_at:
            continue
        opens_inside = candle.timestamp < trade.opened_at

        if candle.low <= trade.stop_loss:
            price = trade.stop_loss if opens_inside else min(trade.stop_loss, candle.open)
            return Exit(_fill_exit(price), ExitReason.STOP, end)
        if candle.high >= trade.take_profit and not opens_inside:
            return Exit(_fill_exit(trade.take_profit), ExitReason.TARGET, end)
    return None


def close_unverified(price: Decimal, at: datetime) -> Exit:
    """Close at the given price, for a gap longer than Kraken's candle history."""
    return Exit(_fill_exit(price), ExitReason.UNVERIFIED, at)


def cost_to_open(trade: OpenTrade) -> Decimal:
    """The money that opening the trade takes, fee included."""
    return _up(trade.size * trade.entry_price * (1 + FEE))


def proceeds(trade: OpenTrade, exit_price: Decimal) -> Decimal:
    """
    The money that closing the trade returns, fee taken off.

    exit_price already includes slippage, as in Exit.price. The profit is
    proceeds - cost_to_open.
    """
    return _down(trade.size * exit_price * (1 - FEE))


def _fill_exit(price: Decimal) -> Decimal:
    return _down(price * (1 - SLIPPAGE))


def _up(value: Decimal) -> Decimal:
    return value.quantize(_UNIT, rounding=ROUND_UP)


def _down(value: Decimal) -> Decimal:
    return value.quantize(_UNIT, rounding=ROUND_DOWN)
