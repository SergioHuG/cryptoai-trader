"""drop discretionary_signals (ADR-049)

Revision ID: c4d8a2f61b37
Revises: b3e9f1a72c08
Create Date: 2026-12-28 00:00:00.000000
"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa


revision: str = 'c4d8a2f61b37'
down_revision: Union[str, None] = 'b3e9f1a72c08'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.drop_index('ix_discretionary_signals_consumed', table_name='discretionary_signals')
    op.drop_table('discretionary_signals')


def downgrade() -> None:
    # Brings back the empty table, not its rows.
    op.create_table(
        'discretionary_signals',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('signal_ref', sa.String(length=36), nullable=False),
        sa.Column('symbol', sa.String(length=20), nullable=False),
        sa.Column('direction', sa.String(length=10), nullable=False),
        sa.Column('conviction', sa.Numeric(precision=4, scale=3), nullable=False),
        sa.Column('provenance', sa.String(length=10), nullable=False),
        sa.Column('submitted_at', sa.DateTime(timezone=True), nullable=False),
        sa.Column('meta_label_consumed', sa.Boolean(), nullable=False),
        sa.Column('consumed_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('signal_ref', name='uq_discretionary_signal_ref'),
    )
    op.create_index('ix_discretionary_signals_consumed', 'discretionary_signals', ['meta_label_consumed'], unique=False)
