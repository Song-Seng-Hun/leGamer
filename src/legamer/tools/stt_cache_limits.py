"""Capacity handling for disposable SQLite caches."""
from contextlib import closing
import sqlite3


def cache_page_limit(db, byte_limit):
    page_size, = db.execute('PRAGMA page_size').fetchone()
    pages = byte_limit // page_size
    return db.execute(f'PRAGMA max_page_count={pages}').fetchone()[0] <= pages


def write_with_pressure(db, write, evict):
    try:
        with db:
            write()
        return
    except sqlite3.OperationalError as error:
        if getattr(error, 'sqlite_errorname', None) != 'SQLITE_FULL' and str(error) != 'database or disk is full':
            raise

    # SQLite rolls back a full write. Retry once with cache-only eviction in
    # the same transaction, so a second failure preserves existing entries.
    with db:
        db.execute('BEGIN IMMEDIATE')
        evict()
        write()



def evict_oldest(db, table, size_expression, needed):
    """Remove old inserted rows and return the estimated bytes still needed."""
    last = None
    with closing(db.execute(f'SELECT rowid, {size_expression} FROM {table} ORDER BY rowid')) as rows:
        for last, size in rows:
            needed -= size or 0
            if needed <= 0:
                break
    if last is not None:
        db.execute(f'DELETE FROM {table} WHERE rowid<=?', (last,))
    return needed
