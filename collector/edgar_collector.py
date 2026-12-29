"""Fetches and parses SEC EDGAR filings (10-K, 8-K) for tracked public companies."""

import json
import logging
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import edgar
from dotenv import load_dotenv
from groq import Groq

import db
try:  # collector/ on sys.path (running a collector script directly)
    from settings import configure_logging, settings
except ImportError:  # imported as collector.<module> from the project root
    from collector.settings import configure_logging, settings
import langfuse_helper

load_dotenv()

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SEED_FILE = Path(__file__).parent / "seed_companies.json"
RATE_LIMIT_SLEEP = 1  # seconds between companies

NO_TEXT = "No description available"

SUMMARY_PROMPT = (
    "In one sentence, explain why this SEC filing signal matters to an "
    "enterprise evaluating this AI vendor as a potential partner.\n\n"
    "Headline: {headline}\n"
    "Filing excerpt: {context}\n\n"
    f"Ground your summary in the excerpt. If the excerpt says '{NO_TEXT}', "
    "rely on the headline alone and keep the summary generic rather than "
    "inventing detail."
)


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

def _set_edgar_identity() -> None:
    name = os.getenv("EDGAR_NAME", "").strip()
    email = os.getenv("EDGAR_EMAIL", "").strip()
    if not name or not email:
        raise EnvironmentError(
            "EDGAR_NAME and EDGAR_EMAIL must be set in .env.\n"
            "  The SEC requires a User-Agent string for all EDGAR requests.\n"
            "  Example:\n"
            "    EDGAR_NAME=Jane Smith\n"
            "    EDGAR_EMAIL=jane@example.com"
        )
    edgar.set_identity(f"{name} {email}")


def _groq_client() -> Groq:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise EnvironmentError(
            "GROQ_API_KEY is not set in .env. Cannot generate summaries."
        )
    return Groq(api_key=api_key)


# ---------------------------------------------------------------------------
# Filing helpers
# ---------------------------------------------------------------------------

def _business_description(filing) -> str:
    """Extract the first 300 chars of a 10-K's business section, or a fallback."""
    try:
        tenk = filing.obj()
        # edgartools exposes the business section via the TenK object
        business = getattr(tenk, "business", None)
        if business:
            text = str(business).strip()
            return text[:300] if text else NO_TEXT
    except Exception:
        pass

    try:
        text = filing.text()
        # Rough heuristic: find "ITEM 1." and grab the next 300 chars
        upper = text.upper()
        idx = upper.find("ITEM 1.")
        if idx != -1:
            snippet = text[idx + 7 : idx + 307].strip()
            return snippet if snippet else NO_TEXT
    except Exception:
        pass

    return NO_TEXT


def _eightk_items(filing) -> list[str]:
    """Return the list of item strings from an 8-K filing object."""
    try:
        eightk = filing.obj()
        items = getattr(eightk, "items", [])
        return list(items) if items else []
    except Exception:
        return []


def _has_item_502(items: list[str]) -> bool:
    return any("5.02" in item for item in items)


ITEM_502_CHARS = 900

# Every Item 5.02 opens with the same boilerplate title, which covers
# departures, elections AND compensation changes. Left in, it burns ~155 chars
# of context and tempts the LLM to report a "departure" the filing body never
# mentions, so strip it and let the actual narrative speak.
_ITEM_502_HEADER_RE = re.compile(
    r"^\s*Item\s*5\.02[.:]?\s*(?:Departure of Directors[^\n]*)?", re.I
)


def _item_502_text(filing) -> str:
    """Extract the narrative text of an 8-K's Item 5.02 (officer changes).

    Mirrors _business_description: try the structured edgartools object first,
    then fall back to searching the raw filing text. Never raises.
    """
    try:
        # edgartools' 8-K object supports item lookup by key, e.g. obj["Item 5.02"]
        text = filing.obj()["Item 5.02"]
        if text:
            snippet = _ITEM_502_HEADER_RE.sub("", str(text), count=1).strip()
            return snippet[:ITEM_502_CHARS] if snippet else NO_TEXT
    except Exception:
        pass

    try:
        text = filing.text()
        upper = text.upper()
        idx = upper.find("ITEM 5.02")
        if idx != -1:
            snippet = _ITEM_502_HEADER_RE.sub(
                "", text[idx : idx + ITEM_502_CHARS + 200], count=1
            ).strip()
            return snippet[:ITEM_502_CHARS] if snippet else NO_TEXT
    except Exception:
        pass

    return NO_TEXT


# ---------------------------------------------------------------------------
# LLM summary
# ---------------------------------------------------------------------------

def _generate_summary(groq: Groq, headline: str, company_name: str, signal_type: str, importance_score: int, context: str = NO_TEXT) -> tuple[str, str | None]:
    """Call Groq to summarise the signal, grounded in extracted filing text.

    Returns (summary, trace_id).
    """
    prompt = SUMMARY_PROMPT.format(headline=headline, context=context)
    response = groq.chat.completions.create(
        model=settings.GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        # 120 was enough for Llama, but gpt-oss spends tokens on reasoning
        # first and returned an empty summary. ~114 are used at "low" effort.
        max_tokens=400,
        temperature=0.3,
        reasoning_effort=settings.GROQ_REASONING_EFFORT,
    )
    summary = response.choices[0].message.content.strip()

    # Traced with the real prompt (including the filing excerpt) and the real
    # summary, so a thin or wrong summary can be diagnosed from the trace.
    trace_id = langfuse_helper.trace_collector_call(
        trace_name="edgar-filing-summary",
        company_name=company_name,
        prompt=prompt,
        response_text=summary,
        model_name=settings.GROQ_MODEL,
        response=response,
        headline=headline,
        signal_type=signal_type,
        importance_score=importance_score,
        extraction_ok=context != NO_TEXT,
    )

    return summary, trace_id


# ---------------------------------------------------------------------------
# Per-company processing
# ---------------------------------------------------------------------------

def _process_company(company: dict, groq: Groq) -> tuple[int, int]:
    """Process one company. Returns (signals_added, errors)."""
    name = company["name"]
    ticker = company["ticker"]
    signals_added = 0
    errors = 0

    edgar_company = edgar.Company(ticker)

    # --- 10-K ---
    try:
        tenk_filings = edgar_company.get_filings(form="10-K")
        # form= is a prefix match, so this also returns 10-K/A amendments.
        # An amendment is a partial filing with no Item 1 Business section, so
        # .latest() picking one meant extraction silently returned nothing --
        # AMD's row carried extraction_ok=false for exactly this reason.
        latest_tenk = next(
            (f for f in tenk_filings if f.form == "10-K"), None
        )
        if latest_tenk:
            filing_date = latest_tenk.filing_date
            description = _business_description(latest_tenk)
            headline = (
                f"{name} filed 10-K for fiscal year ending {filing_date}"
            )
            summary, trace_id = _generate_summary(
                groq, headline, name, "annual_filing", 40, context=description
            )
            inserted = db.insert_signal(
                company_name=name,
                ticker=ticker,
                signal_type="annual_filing",
                signal_date=filing_date,
                headline=headline,
                summary=summary,
                source_url=f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={ticker}&type=10-K",
                importance_score=40,
                raw_data={
                    "description": description,
                    "extraction_ok": description != NO_TEXT,
                },
                langfuse_trace_id=trace_id,
            )
            if inserted:
                signals_added += 1
    except Exception as exc:
        log.error(f"[10-K error] {name}: {exc}")
        errors += 1

    # --- 8-K (most recent 3) ---
    try:
        eightk_filings = edgar_company.get_filings(form="8-K")
        recent_3 = eightk_filings.latest(3)
        # latest(n>1) returns a Filings collection; iterate it
        filing_list = list(recent_3) if hasattr(recent_3, "__iter__") else [recent_3]
        for filing in filing_list:
            try:
                filing_date = filing.filing_date
                items = _eightk_items(filing)
                items_str = ", ".join(items) if items else "unknown"

                if not _has_item_502(items):
                    continue  # only create signals for executive changes

                item_502_text = _item_502_text(filing)
                headline = (
                    f"{name}: officer change disclosed in 8-K ({filing_date})"
                )
                summary, trace_id = _generate_summary(
                    groq, headline, name, "executive_change", 75,
                    context=item_502_text,
                )
                inserted = db.insert_signal(
                    company_name=name,
                    ticker=ticker,
                    signal_type="executive_change",
                    signal_date=filing_date,
                    headline=headline,
                    summary=summary,
                    source_url=f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={ticker}&type=8-K",
                    importance_score=75,
                    raw_data={
                        "items": items_str,
                        "item_502_text": item_502_text,
                        "extraction_ok": item_502_text != NO_TEXT,
                    },
                    langfuse_trace_id=trace_id,
                )
                if inserted:
                    signals_added += 1

            except Exception as exc:
                log.error(f"[8-K filing error] {name}: {exc}")
                errors += 1

    except Exception as exc:
        log.error(f"[8-K error] {name}: {exc}")
        errors += 1

    return signals_added, errors


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run() -> None:
    configure_logging()
    settings.require("postgres", "groq", "edgar")
    _set_edgar_identity()
    groq = _groq_client()

    with open(SEED_FILE) as f:
        all_companies = json.load(f)

    public_companies = [c for c in all_companies if c.get("ticker")]
    total = len(public_companies)
    total_signals = 0
    total_errors = 0
    started_at = datetime.now(tz=timezone.utc)

    log.info(f"EDGAR collector starting — {total} public companies to process.\n")

    for i, company in enumerate(public_companies, start=1):
        name = company["name"]
        ticker = company["ticker"]
        log.info(f"Processing {name} ({i}/{total})...")

        try:
            signals, errors = _process_company(company, groq)
            total_signals += signals
            total_errors += errors
            log.info("%s: %s signal(s) added, %s error(s)", name, signals, errors)
        except Exception as exc:
            log.error(f"ERROR processing {name} ({ticker}): {exc}")
            total_errors += 1

        if i < total:
            time.sleep(RATE_LIMIT_SLEEP)

    db.log_run(
        collector_name="edgar_collector",
        companies_processed=total,
        signals_added=total_signals,
        errors=total_errors,
        started_at=started_at,
    )

    log.error(
        f"\nDone. {total_signals} signals added, {total_errors} errors."
    )


if __name__ == "__main__":
    run()
