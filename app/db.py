"""SQLAlchemy database engine and session management.

Supports:
- SQLite locally (e.g. sqlite:///bot.db)
- Neon pooled PostgreSQL on Render (pool_pre_ping=True, pool_recycle=180)

Note: /health must NEVER import or query this module.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker
from sqlalchemy.pool import StaticPool

logger = logging.getLogger(__name__)


class Base(DeclarativeBase):
    """Shared SQLAlchemy 2.0 declarative base."""


def normalize_database_url(raw_url: str) -> str:
    """Normalize Postgres URLs to use psycopg v3 driver."""
    url = (raw_url or "").strip()
    if not url:
        return "sqlite:///bot.db"
    if url.startswith("postgres://"):
        return "postgresql+psycopg://" + url[len("postgres://") :]
    if url.startswith("postgresql://"):
        return "postgresql+psycopg://" + url[len("postgresql://") :]
    return url


def build_engine(database_url: str) -> Engine:
    """Create a configured SQLAlchemy Engine for SQLite or PostgreSQL."""
    normalized = normalize_database_url(database_url)
    if normalized.startswith("sqlite"):
        kwargs: dict = {
            "connect_args": {"check_same_thread": False},
        }
        if normalized in ("sqlite://", "sqlite:///:memory:"):
            kwargs["poolclass"] = StaticPool
        return create_engine(normalized, **kwargs)

    # PostgreSQL (Neon pooled or direct): guard against idle disconnects.
    return create_engine(
        normalized,
        pool_pre_ping=True,
        pool_recycle=180,
        pool_size=5,
        max_overflow=10,
    )


class Database:
    """Encapsulates SQLAlchemy Engine, session factory, and schema creation."""

    def __init__(self, database_url: str) -> None:
        self.url = normalize_database_url(database_url)
        self.engine = build_engine(self.url)
        self.SessionLocal = sessionmaker(
            bind=self.engine,
            autoflush=False,
            autocommit=False,
            expire_on_commit=False,
        )

    def init_schema(self) -> None:
        """Create missing tables idempotently (safe to call on startup)."""
        # Import models so metadata is populated before create_all.
        import app.models  # noqa: F401

        Base.metadata.create_all(bind=self.engine)
        backend = "sqlite" if self.url.startswith("sqlite") else "postgresql"
        logger.info("Database schema initialized backend=%s", backend)

    @contextmanager
    def session(self) -> Iterator[Session]:
        """Yield a transactional SQLAlchemy session."""
        sess = self.SessionLocal()
        try:
            yield sess
            sess.commit()
        except Exception:
            sess.rollback()
            raise
        finally:
            sess.close()

    def dispose(self) -> None:
        self.engine.dispose()
