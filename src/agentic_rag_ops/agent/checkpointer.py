import sqlite3

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver

from agentic_rag_ops.config import settings


def create_checkpointer(
    backend: str | None = None,
    db_uri: str | None = None,
) -> BaseCheckpointSaver:
    selected_backend = backend or settings.checkpointer_backend
    uri = db_uri or settings.checkpoint_db_uri

    if selected_backend == "memory":
        return InMemorySaver()

    if selected_backend == "sqlite":
        conn = sqlite3.connect(uri, check_same_thread=False)
        return SqliteSaver(conn)

    if selected_backend == "postgres":
        try:
            from langgraph.checkpoint.postgres import PostgresSaver
            from psycopg_pool import ConnectionPool
        except ImportError as exc:
            raise ImportError(
                "Postgres backend requires `langgraph-checkpoint-postgres` and `psycopg[binary,pool]`."
            ) from exc

        pool = ConnectionPool(conninfo=uri, max_size=10, kwargs={"autocommit": True})
        saver = PostgresSaver(pool)
        saver.setup()
        return saver

    raise ValueError(f"Unsupported checkpointer backend: {selected_backend}")
