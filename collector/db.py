"""Database connection helpers and upsert utilities for the collector layer."""

import logging
import os
import sys
from datetime import datetime, timezone

import psycopg2
import psycopg2.extras
from dotenv import load_dotenv

load_dotenv()

try:  # collector/ on sys.path (running a collector script directly)
    from settings import settings
except ImportError:  # imported as collector.<module> from the project root
    from collector.settings import settings

log = logging.getLogger(__name__)

_DATABASE_URL = os.getenv("DATABASE_URL")

# Fail loudly rather than hang. Overridable for a slow link or a heavy query.
CONNECT_TIMEOUT_S = settings.PG_CONNECT_TIMEOUT_S
STATEMENT_TIMEOUT_MS = settings.PG_STATEMENT_TIMEOUT_MS

_CREATE_TABLES_SQL = """
CREATE TABLE IF NOT EXISTS ai_company_signals (
  id                SERIAL PRIMARY KEY,
  company_name      TEXT NOT NULL,
  ticker            TEXT,
  signal_type       TEXT NOT NULL,
  signal_date       DATE,
  headline          TEXT,
  summary           TEXT,
  source_url        TEXT,
  importance_score  INT CHECK (importance_score BETWEEN 0 AND 100),
  raw_data          JSONB,
  langfuse_trace_id TEXT,
  created_at        TIMESTAMP DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_company_signal
  ON ai_company_signals(company_name, signal_type);

CREATE INDEX IF NOT EXISTS idx_signal_date
  ON ai_company_signals(signal_date DESC);

CREATE INDEX IF NOT EXISTS idx_importance
  ON ai_company_signals(importance_score DESC);

CREATE TABLE IF NOT EXISTS collection_runs (
  id                  SERIAL PRIMARY KEY,
  collector_name      TEXT,
  companies_processed INT,
  signals_added       INT,
  errors              INT,
  started_at          TIMESTAMP,
  finished_at         TIMESTAMP
);

CREATE TABLE IF NOT EXISTS brief_costs (
  id                SERIAL PRIMARY KEY,
  company_name      TEXT NOT NULL,
  cost_cents        NUMERIC(10, 6),
  input_tokens      INT,
  output_tokens     INT,
  model             TEXT,
  date              DATE,
  created_at        TIMESTAMP DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_brief_cost_company_date
  ON brief_costs(company_name, date);

CREATE TABLE IF NOT EXISTS brief_cache (
  id                SERIAL PRIMARY KEY,
  company_name      TEXT NOT NULL,
  brief             TEXT,
  cache_date        DATE NOT NULL,
  review_status     TEXT DEFAULT 'auto_ok',
  confidence        JSONB,
  review_notes      TEXT,
  reviewed_at       TIMESTAMP,
  created_at        TIMESTAMP DEFAULT NOW(),
  UNIQUE(company_name, cache_date)
);

CREATE INDEX IF NOT EXISTS idx_brief_cache_company_date
  ON brief_cache(company_name, cache_date);

-- Migrations for brief_cache created before the human-review columns existed.
-- ADD COLUMN IF NOT EXISTS is a no-op when the column is already present. These
-- must run before any index that references the new columns.
ALTER TABLE brief_cache ADD COLUMN IF NOT EXISTS review_status TEXT DEFAULT 'auto_ok';
ALTER TABLE brief_cache ADD COLUMN IF NOT EXISTS confidence JSONB;
ALTER TABLE brief_cache ADD COLUMN IF NOT EXISTS review_notes TEXT;
ALTER TABLE brief_cache ADD COLUMN IF NOT EXISTS reviewed_at TIMESTAMP;

-- app_users, not users: Supabase provides its own auth.users in the same
-- database, and a bare "users" resolves by search_path.
CREATE TABLE IF NOT EXISTS app_users (
  id             SERIAL PRIMARY KEY,
  email          TEXT NOT NULL UNIQUE,
  password_hash  TEXT NOT NULL,
  role           TEXT NOT NULL DEFAULT 'viewer' CHECK (role IN ('viewer', 'analyst')),
  is_active      BOOLEAN NOT NULL DEFAULT TRUE,
  created_at     TIMESTAMP DEFAULT NOW()
);

-- Who signed off, not just that someone did. Without this the audit trail
-- records a timestamp and notes but no accountable person, which is the
-- thing a procurement review actually needs.
ALTER TABLE brief_cache ADD COLUMN IF NOT EXISTS reviewed_by TEXT;

CREATE INDEX IF NOT EXISTS idx_brief_cache_review_status
  ON brief_cache(review_status);
"""

_INSERT_SIGNAL_SQL = """
INSERT INTO ai_company_signals
  (company_name, ticker, signal_type, signal_date, headline, summary,
   source_url, importance_score, raw_data, langfuse_trace_id)
VALUES
  (%(company_name)s, %(ticker)s, %(signal_type)s, %(signal_date)s,
   %(headline)s, %(summary)s, %(source_url)s, %(importance_score)s,
   %(raw_data)s, %(langfuse_trace_id)s)
"""

_DUPLICATE_CHECK_SQL = """
SELECT 1 FROM ai_company_signals
WHERE company_name = %(company_name)s
  AND signal_type  = %(signal_type)s
  AND headline     = %(headline)s
  AND signal_date  = %(signal_date)s
LIMIT 1
"""

_UPDATE_SIGNAL_SUMMARY_SQL = """
UPDATE ai_company_signals
SET    summary           = %(summary)s,
       raw_data          = %(raw_data)s,
       langfuse_trace_id = %(langfuse_trace_id)s
WHERE  id = %(signal_id)s
"""

_GET_SIGNALS_SQL = """
SELECT id, company_name, ticker, signal_type, signal_date, headline,
       summary, source_url, importance_score, raw_data,
       langfuse_trace_id, created_at
FROM   ai_company_signals
WHERE  company_name = %(company_name)s
  AND  (%(signal_type)s IS NULL OR signal_type = %(signal_type)s)
  AND  signal_date >= CURRENT_DATE - %(days)s * INTERVAL '1 day'
ORDER  BY signal_date DESC, importance_score DESC
"""

_LOG_RUN_SQL = """
INSERT INTO collection_runs
  (collector_name, companies_processed, signals_added, errors,
   started_at, finished_at)
VALUES
  (%(collector_name)s, %(companies_processed)s, %(signals_added)s,
   %(errors)s, %(started_at)s, %(finished_at)s)
"""

_LOG_BRIEF_COST_SQL = """
INSERT INTO brief_costs
  (company_name, cost_cents, input_tokens, output_tokens, model, date)
VALUES
  (%(company_name)s, %(cost_cents)s, %(input_tokens)s, %(output_tokens)s,
   %(model)s, %(date)s)
"""


def get_connection() -> psycopg2.extensions.connection:
    """Return a new psycopg2 connection using DATABASE_URL from the environment."""
    if not _DATABASE_URL:
        log.error(
            "ERROR: DATABASE_URL is not set.\n"
            "  1. Copy .env.example to .env in the project root.\n"
            "  2. Set DATABASE_URL, e.g.:\n"
            "       DATABASE_URL=postgresql://user:password@localhost:5432/mycroft\n"
            "  3. Make sure Postgres is running and the database exists."
        )
        sys.exit(1)

    try:
        # Without these a hung server blocks the caller forever: a brief
        # request would never return, and a collector would stall mid-run.
        conn = psycopg2.connect(
            _DATABASE_URL,
            connect_timeout=CONNECT_TIMEOUT_S,
            options=f"-c statement_timeout={STATEMENT_TIMEOUT_MS}",
        )
        return conn
    except psycopg2.OperationalError as exc:
        log.error(
            f"ERROR: Could not connect to Postgres.\n"
            f"  DATABASE_URL: {_DATABASE_URL}\n"
            f"  Underlying error: {exc}\n\n"
            "  Check that:\n"
            "    - Postgres is running (pg_isready or 'brew services list')\n"
            "    - The database named in DATABASE_URL exists\n"
            "    - The credentials in .env are correct"
        )
        sys.exit(1)


def create_tables() -> None:
    """Create all tables and indexes if they do not already exist."""
    conn = get_connection()
    try:
        with conn:
            with conn.cursor() as cur:
                cur.execute(_CREATE_TABLES_SQL)
    finally:
        conn.close()


def insert_signal(
    company_name: str,
    ticker: str | None,
    signal_type: str,
    signal_date,
    headline: str,
    summary: str,
    source_url: str,
    importance_score: int,
    raw_data: dict | None = None,
    *,
    langfuse_trace_id: str | None = None,
) -> bool:
    """Insert a signal row, skipping duplicates.

    Returns True if the row was inserted, False if it already existed.
    """
    params = {
        "company_name": company_name,
        "ticker": ticker,
        "signal_type": signal_type,
        "signal_date": signal_date,
        "headline": headline,
        "summary": summary,
        "source_url": source_url,
        "importance_score": importance_score,
        "raw_data": psycopg2.extras.Json(raw_data or {}),
        "langfuse_trace_id": langfuse_trace_id,
    }

    conn = get_connection()
    try:
        with conn:
            with conn.cursor() as cur:
                cur.execute(_DUPLICATE_CHECK_SQL, params)
                if cur.fetchone():
                    return False
                cur.execute(_INSERT_SIGNAL_SQL, params)
    finally:
        conn.close()

    return True


def update_signal_summary(
    signal_id: int,
    summary: str,
    raw_data: dict,
    *,
    langfuse_trace_id: str | None = None,
) -> None:
    """Rewrite an existing signal's summary and raw_data in place.

    Only these columns are touched; the row's identity (company, headline,
    date, type, source_url, importance_score) is left untouched.
    """
    params = {
        "signal_id": signal_id,
        "summary": summary,
        "raw_data": psycopg2.extras.Json(raw_data or {}),
        "langfuse_trace_id": langfuse_trace_id,
    }

    conn = get_connection()
    try:
        with conn:
            with conn.cursor() as cur:
                cur.execute(_UPDATE_SIGNAL_SUMMARY_SQL, params)
    finally:
        conn.close()


def get_signals(
    company_name: str,
    signal_type: str | None = None,
    days: int = 30,
) -> list[dict]:
    """Return recent signals for a company as a list of dicts."""
    params = {
        "company_name": company_name,
        "signal_type": signal_type,
        "days": days,
    }

    conn = get_connection()
    try:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(_GET_SIGNALS_SQL, params)
            return [dict(row) for row in cur.fetchall()]
    finally:
        conn.close()


def log_run(
    collector_name: str,
    companies_processed: int,
    signals_added: int,
    errors: int,
    started_at: datetime,
) -> None:
    """Record a completed collection run."""
    finished_at = datetime.now(tz=timezone.utc)
    params = {
        "collector_name": collector_name,
        "companies_processed": companies_processed,
        "signals_added": signals_added,
        "errors": errors,
        "started_at": started_at,
        "finished_at": finished_at,
    }

    conn = get_connection()
    try:
        with conn:
            with conn.cursor() as cur:
                cur.execute(_LOG_RUN_SQL, params)
    finally:
        conn.close()


def log_brief_cost(
    company_name: str,
    cost_cents: float,
    input_tokens: int,
    output_tokens: int,
    model: str,
) -> None:
    """Log the cost of a brief generation run."""
    from datetime import date
    params = {
        "company_name": company_name,
        "cost_cents": cost_cents,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "model": model,
        "date": date.today(),
    }

    conn = get_connection()
    try:
        with conn:
            with conn.cursor() as cur:
                cur.execute(_LOG_BRIEF_COST_SQL, params)
    finally:
        conn.close()


if __name__ == "__main__":
    create_tables()
    print("Tables created.")
