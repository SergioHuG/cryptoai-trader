# Agents Module — Claude Code Context

## Purpose
This module contains all AI agents. Each agent has a single responsibility.
The coordinator sequences data → technical signal → risk gate; it does not synthesize or call an LLM (ADR-049).

## Agent Responsibilities
| Module | File | Responsibility |
|---|---|---|
| Coordinator | `coordinator.py` | Deterministic orchestrator: KrakenClient → TechnicalAnalyst → RiskGate. No LLM (ADR-049) |
| Technical | `technical.py` | EMA 9/21 crossover, RSI, volume filter. Role: null benchmark S3 must beat (ADR-050) |
| Risk Gate | `risk.py` | HARDCODED limits enforcement — final gate before execution |

`sentiment.py` and `fundamental.py` are retired docstring stubs (ADR-049), deleted in a post-pilot PR.
Sentiment may return only as a feature under `research/features/`, never as an agent.

## Critical Rules for This Module
- `risk.py` constants are NEVER modified without explicit human instruction
- The risk gate is NEVER bypassed — every signal passes through it
- The coordinator runs sequentially; there is no event bus and no parallel agent fan-out (ADR-049)
- Agents return structured Pydantic models, never raw dicts
- Each agent must handle its own exceptions — one failing agent does not kill the pipeline

## Risk Constants (defined here, referenced everywhere)
```python
MAX_RISK_PER_TRADE_PCT = 0.01
MAX_POSITION_FRACTION = 1/3
ROUND_TRIP_COST = 0.013
MAX_CONCURRENT_POSITIONS = 3
DAILY_DRAWDOWN_KILL_SWITCH_PCT = 0.05
SIGNAL_TIMEOUT_SECONDS = 90
```

## Signal Flow
```
technical.py ──► coordinator.py ──► risk.py ──► notifications/
```
From S3 the coordinator consumes a `research.seam.SignalPacket` instead (ADR-008).

## Testing Requirements
- `risk.py` requires 100% test coverage before any other agent is built
- Every signal calculation in `technical.py` must have unit tests with known inputs/outputs
- Coordinator must have integration tests covering approve and reject paths
