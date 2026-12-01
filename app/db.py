from collections.abc import Iterator
from contextlib import contextmanager

import psycopg
from psycopg.rows import dict_row

from app.config import DATABASE_URL


@contextmanager
def connection() -> Iterator[psycopg.Connection]:
    # prepare_threshold=None keeps statements compatible with the Supabase transaction pooler.
    with psycopg.connect(DATABASE_URL, row_factory=dict_row, prepare_threshold=None) as conn:
        yield conn
