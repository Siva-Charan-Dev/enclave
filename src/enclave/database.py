"""PostgreSQL in service, SQLite for a laptop and for tests. The same statements run on both."""

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql, sqlite


def connect(url: str, tables: sa.MetaData) -> sa.Engine:
    if url.startswith("postgresql://"):
        url = "postgresql+psycopg://" + url.removeprefix("postgresql://")
    if url.startswith("sqlite"):
        memory = url in ("sqlite://", "sqlite:///:memory:")
        engine = sa.create_engine(
            url, connect_args={"timeout": 30, "check_same_thread": False}, **({"poolclass": sa.StaticPool} if memory else {})
        )

        @sa.event.listens_for(engine, "connect")
        def _setup(c, _):
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("PRAGMA foreign_keys=ON")
    else:
        engine = sa.create_engine(url, pool_pre_ping=True)
    with engine.begin() as c:
        if engine.dialect.name == "postgresql":
            c.execute(sa.text("SELECT pg_advisory_xact_lock(716253)"))  # several copies may start at the same time
        tables.create_all(c)
    return engine


def insert(engine: sa.Engine, table: sa.Table):
    """An insert that knows ON CONFLICT."""
    return (postgresql if engine.dialect.name == "postgresql" else sqlite).insert(table)
