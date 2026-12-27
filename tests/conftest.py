import os

import pytest
import sqlalchemy as sa

from enclave.contract import SiteConfig


@pytest.fixture
def config():
    return SiteConfig(models=["small", "large"], default_model="small", search="hybrid", check=False)


@pytest.fixture
def database():
    """A fresh database per call: SQLite in memory, or PostgreSQL when TEST_POSTGRES is set (as on GitHub)."""
    url = os.environ.get("TEST_POSTGRES")
    made = []

    def make() -> str:
        if not url:
            return "sqlite://"
        name = f"t_{os.getpid()}_{os.urandom(4).hex()}"
        admin = sa.create_engine(url.replace("postgresql://", "postgresql+psycopg://"), isolation_level="AUTOCOMMIT")
        with admin.connect() as c:
            c.execute(sa.text(f"CREATE DATABASE {name}"))
        made.append((admin, name))
        return url.rsplit("/", 1)[0] + "/" + name

    yield make
    for admin, name in made:
        with admin.connect() as c:
            c.execute(sa.text(f"DROP DATABASE {name} WITH (FORCE)"))
        admin.dispose()
