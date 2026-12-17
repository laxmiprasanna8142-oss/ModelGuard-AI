from pathlib import Path

from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine, inspect

from app.db.base import Base
from app.db import models  # noqa: F401


def test_alembic_initial_migration_creates_all_orm_tables(tmp_path: Path, monkeypatch) -> None:
    """Verify Alembic migrations load cleanly and match all ORM tables."""
    backend_dir = Path(__file__).resolve().parents[1]
    alembic_ini = backend_dir / "alembic.ini"
    assert alembic_ini.exists()

    db_file = tmp_path / "alembic_test.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    monkeypatch.setenv("DATABASE_URL", db_url)

    cfg = Config(str(alembic_ini))
    script = ScriptDirectory.from_config(cfg)
    assert len(script.get_heads()) == 1

    command.upgrade(cfg, "head")

    engine = create_engine(db_url)
    inspected_tables = set(inspect(engine).get_table_names())
    expected_tables = set(Base.metadata.tables.keys())
    assert expected_tables.issubset(inspected_tables)
    assert "alembic_version" in inspected_tables
    engine.dispose()
