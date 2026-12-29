"""
The Alembic migrations, run on an empty SQLite file.

SQLite only shows that the steps run and match the models. PostgreSQL's own types and
locks are not covered here.
"""
from pathlib import Path

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from sqlalchemy import create_engine, inspect

from database.models import Base

MIGRATIONS = Path(__file__).parents[2] / "database" / "migrations"
BEFORE_ADR_049 = "b3e9f1a72c08"


@pytest.fixture
def database(tmp_path, monkeypatch):
    """The Alembic config and an engine for one empty database."""
    url = f"sqlite:///{tmp_path / 'test.db'}"
    monkeypatch.setenv("DATABASE_URL", url)  # env.py puts this before the config
    config = Config()  # without alembic.ini, whose logging setup would mute other tests
    config.set_main_option("script_location", str(MIGRATIONS))
    config.set_main_option("sqlalchemy.url", url)
    engine = create_engine(url)
    yield config, engine
    engine.dispose()


def _tables(engine):
    """Every table's columns, indexes and unique constraints."""
    inspector = inspect(engine)
    return {
        name: (
            [(c["name"], str(c["type"]), c["nullable"]) for c in inspector.get_columns(name)],
            sorted(i["name"] for i in inspector.get_indexes(name)),
            sorted(u["name"] for u in inspector.get_unique_constraints(name)),
        )
        for name in inspector.get_table_names()
    }


def test_migrations_build_exactly_the_models(database):
    config, engine = database
    command.upgrade(config, "head")
    with engine.connect() as connection:
        context = MigrationContext.configure(connection, opts={"compare_type": True})
        assert compare_metadata(context, Base.metadata) == []


def test_only_the_discretionary_table_goes_and_it_can_come_back(database):
    config, engine = database
    command.upgrade(config, BEFORE_ADR_049)
    before = _tables(engine)
    assert "discretionary_signals" in before

    command.upgrade(config, "c4d8a2f61b37")
    after = _tables(engine)
    assert "discretionary_signals" not in after
    assert after == {k: v for k, v in before.items() if k != "discretionary_signals"}

    command.downgrade(config, BEFORE_ADR_049)
    assert _tables(engine) == before


def test_every_migration_can_be_undone(database):
    config, engine = database
    command.upgrade(config, "head")
    command.downgrade(config, "base")
    assert set(_tables(engine)) == {"alembic_version"}
