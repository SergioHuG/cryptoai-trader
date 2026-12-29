"""
notifications package — HITL interface between the AI pipeline and the human approver.

Public surface:
    TelegramNotifier        — push approval requests, await human decision
    ReviewerStateLogger     — persist decisions, detect override rate drift
    TradeSignal, ApprovalResult — shared DTOs
"""
from notifications.reviewer_state import ReviewerStateLogger
from notifications.telegram import TelegramNotifier
from notifications.types import ApprovalResult, TradeSignal

__all__ = [
    "TelegramNotifier",
    "ReviewerStateLogger",
    "TradeSignal",
    "ApprovalResult",
]