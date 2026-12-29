"""Every environment-driven setting, validated in one place.

Previously these were 36 scattered `os.getenv` calls with inline defaults. A
missing or wrong value surfaced wherever it happened to be read -- often deep
inside a tool call, as a confusing error about something else. Worse, a typo'd
key silently fell back to its default and the system ran on wrong config.

Settings are read once at import. Nothing here raises on its own: an entry
point declares what it needs with `settings.require(...)`, which reports every
missing key at once instead of failing on the first.

Timeouts and limits live here too, so they can be tuned without a code change.
"""

import logging
import os
import sys

from dotenv import load_dotenv

load_dotenv()


def _env(key: str, default: str | None = None) -> str | None:
    """Read a key, treating blank and whitespace-only as absent."""
    value = os.getenv(key, default)
    if value is None:
        return None
    value = value.strip()
    return value or default


class MissingSettings(RuntimeError):
    """Raised at startup when required configuration is absent."""


class Settings:
    """Resolved configuration. Instantiated once as `settings` below."""

    # --- credentials and endpoints -------------------------------------
    DATABASE_URL = _env("DATABASE_URL")
    GROQ_API_KEY = _env("GROQ_API_KEY")
    GITHUB_TOKEN = _env("GITHUB_TOKEN")
    AWS_REGION = _env("AWS_REGION", "us-east-1")

    NEO4J_URI = _env("NEO4J_URI")
    NEO4J_USER = _env("NEO4J_USER")
    NEO4J_PASSWORD = _env("NEO4J_PASSWORD")

    LANGFUSE_PUBLIC_KEY = _env("LANGFUSE_PUBLIC_KEY")
    LANGFUSE_SECRET_KEY = _env("LANGFUSE_SECRET_KEY")
    LANGFUSE_HOST = _env("LANGFUSE_HOST", "https://cloud.langfuse.com")

    # The SEC rejects requests without a User-Agent identifying a real person.
    EDGAR_NAME = _env("EDGAR_NAME")
    EDGAR_EMAIL = _env("EDGAR_EMAIL")

    # --- models --------------------------------------------------------
    # Providers retire models without notice; Groq removed
    # llama-3.3-70b-versatile and broke both collectors at once. A model ID is
    # a dependency that cannot be pinned, so it lives here, overridable.
    GROQ_MODEL = _env("GROQ_MODEL", "openai/gpt-oss-20b")
    GROQ_REASONING_EFFORT = _env("GROQ_REASONING_EFFORT", "low")
    BEDROCK_MODEL = _env("BEDROCK_MODEL", "us.amazon.nova-micro-v1:0")

    # --- limits and timeouts -------------------------------------------
    # Groq's binding limit is tokens per MINUTE, not a daily cap.
    GROQ_TOKENS_PER_MINUTE = int(_env("GROQ_TOKENS_PER_MINUTE", "8000"))

    PG_CONNECT_TIMEOUT_S = int(_env("PG_CONNECT_TIMEOUT_S", "10"))
    PG_STATEMENT_TIMEOUT_MS = int(_env("PG_STATEMENT_TIMEOUT_MS", "30000"))
    NEO4J_CONNECT_TIMEOUT_S = float(_env("NEO4J_CONNECT_TIMEOUT_S", "10"))
    NEO4J_RETRY_TIME_S = float(_env("NEO4J_RETRY_TIME_S", "15"))
    BEDROCK_CONNECT_TIMEOUT_S = float(_env("BEDROCK_CONNECT_TIMEOUT_S", "10"))
    BEDROCK_READ_TIMEOUT_S = float(_env("BEDROCK_READ_TIMEOUT_S", "30"))
    BEDROCK_MAX_ATTEMPTS = int(_env("BEDROCK_MAX_ATTEMPTS", "3"))

    # --- auth -----------------------------------------------------------
    # Signing key for session tokens. No default on purpose: a hardcoded
    # fallback would silently make every deployment forgeable.
    JWT_SECRET = _env("JWT_SECRET")
    JWT_TTL_HOURS = int(_env("JWT_TTL_HOURS", "12"))

    LOG_LEVEL = (_env("LOG_LEVEL", "INFO") or "INFO").upper()

    # Which keys each entry point needs. Named so an error can say what to fix.
    GROUPS = {
        "postgres": ["DATABASE_URL"],
        "groq": ["GROQ_API_KEY"],
        "neo4j": ["NEO4J_URI", "NEO4J_USER", "NEO4J_PASSWORD"],
        "edgar": ["EDGAR_NAME", "EDGAR_EMAIL"],
        "github": ["GITHUB_TOKEN"],
        "langfuse": ["LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"],
        "auth": ["JWT_SECRET"],
    }

    def missing(self, *groups: str) -> list[str]:
        """Keys absent from the named groups, as a flat list."""
        absent = []
        for group in groups:
            for key in self.GROUPS[group]:
                if not getattr(self, key):
                    absent.append(key)
        return absent

    def require(self, *groups: str) -> None:
        """Fail at startup, naming every missing key, not just the first.

        Call this from an entry point before any work begins, so a
        misconfigured run stops immediately instead of halfway through a
        collection with rows already written.
        """
        absent = self.missing(*groups)
        if not absent:
            return
        raise MissingSettings(
            "Missing required configuration: "
            + ", ".join(absent)
            + "\n  Set these in .env (see .env.example), then re-run."
        )

    def has(self, *groups: str) -> bool:
        """True when everything in the named groups is set. For optional deps."""
        return not self.missing(*groups)


settings = Settings()


_LOGGING_CONFIGURED = False


def configure_logging(level: str | None = None) -> None:
    """Set up logging once, for scripts and services alike.

    Replaces ~76 print() calls in pipeline code. Prints are invisible to any
    filter or alert, which is how a silently disabled Langfuse handler went
    unnoticed: the warning scrolled past in a cron log nobody reads.

    CLI tools that exist to print a report (verify, setup_check, audit) keep
    using print -- that output is the product, not a diagnostic.
    """
    global _LOGGING_CONFIGURED
    if _LOGGING_CONFIGURED:
        return
    logging.basicConfig(
        level=getattr(logging, level or settings.LOG_LEVEL, logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)-22s %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )
    # These are chatty at INFO and drown out our own lines.
    for noisy in ("httpx", "httpcore", "urllib3", "botocore", "boto3", "boto",
              "neo4j", "openai", "groq", "pyrate_limiter", "edgar"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    _LOGGING_CONFIGURED = True
