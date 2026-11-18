"""Supervisor agent using LangGraph StateGraph for orchestration."""

import sys
import logging
import os
import re
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from typing import Annotated, Literal
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage, SystemMessage
from dotenv import load_dotenv

from agents.llm import get_llm, flush_traces, trace_config
from agents.scoring import compute_confidence
from agents.specialists import (
    run_financial_agent,
    run_technology_agent,
    run_news_agent,
    run_personnel_agent,
    run_competitive_agent,
)
from collector.db import log_brief_cost

load_dotenv()

log = logging.getLogger(__name__)

# Amazon Nova Micro pricing (us regions), per AWS Bedrock pricing page.
NOVA_MICRO_INPUT_PRICE_PER_1M = 0.035
NOVA_MICRO_OUTPUT_PRICE_PER_1M = 0.14


# ---------------------------------------------------------------------------
# Define Graph State
# ---------------------------------------------------------------------------


class BriefState(TypedDict):
    """State for the vendor intelligence brief generation graph."""

    company_name: str
    messages: Annotated[list, add_messages]
    financial_output: str
    technology_output: str
    news_output: str
    personnel_output: str
    competitive_output: str
    next_agent: str
    brief: str
    input_tokens: int
    output_tokens: int
    confidence: dict
    needs_review: bool


# ---------------------------------------------------------------------------
# Supervisor Node
# ---------------------------------------------------------------------------


def supervisor_node(state: BriefState) -> BriefState:
    """Route to the next agent based on what's been collected."""
    llm = get_llm()

    # Track what's been collected
    collected = []
    if state.get("financial_output"):
        collected.append("financial")
    if state.get("technology_output"):
        collected.append("technology")
    if state.get("news_output"):
        collected.append("news")
    if state.get("personnel_output"):
        collected.append("personnel")
    if state.get("competitive_output"):
        collected.append("competitive")

    all_agents = ["financial", "technology", "news", "personnel", "competitive"]
    remaining = [a for a in all_agents if a not in collected]

    # If all agents have run, move to synthesis
    if not remaining:
        return {**state, "next_agent": "synthesize"}

    # Ask LLM which agent to run next
    system = """You are orchestrating a vendor intelligence analysis.
Choose the next specialist agent to run based on what's already been collected.
Return ONLY one word from the available options."""

    user = f"""Analyzing: {state["company_name"]}
Already collected: {", ".join(collected) if collected else "nothing yet"}
Still needed: {", ".join(remaining)}

Which agent should run next?
Choose from: {", ".join(remaining)}
Return only the agent name, nothing else."""

    response = llm.invoke(
        [SystemMessage(content=system), HumanMessage(content=user)]
    )

    next_agent = response.content.strip().lower()

    # Validate and fallback
    if next_agent not in remaining:
        next_agent = remaining[0]

    log.info(f"Supervisor → routing to: {next_agent}")

    usage = getattr(response, "usage_metadata", None) or {}
    input_tokens = state.get("input_tokens", 0) + usage.get("input_tokens", 0)
    output_tokens = state.get("output_tokens", 0) + usage.get("output_tokens", 0)

    return {
        **state,
        "next_agent": next_agent,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    }


# ---------------------------------------------------------------------------
# Agent Nodes
# ---------------------------------------------------------------------------


def _accumulate(state: BriefState, in_tok: int, out_tok: int) -> tuple[int, int]:
    """Add newly-used tokens to the running totals in state."""
    return (
        state.get("input_tokens", 0) + in_tok,
        state.get("output_tokens", 0) + out_tok,
    )


def financial_node(state: BriefState) -> BriefState:
    """Run financial specialist agent."""
    log.info("Running Financial agent...")
    output, in_tok, out_tok = run_financial_agent(state["company_name"])
    input_tokens, output_tokens = _accumulate(state, in_tok, out_tok)
    return {
        **state,
        "financial_output": output,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    }


def technology_node(state: BriefState) -> BriefState:
    """Run technology specialist agent."""
    log.info("Running Technology agent...")
    output, in_tok, out_tok = run_technology_agent(state["company_name"])
    input_tokens, output_tokens = _accumulate(state, in_tok, out_tok)
    return {
        **state,
        "technology_output": output,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    }


def news_node(state: BriefState) -> BriefState:
    """Run news specialist agent."""
    log.info("Running News agent...")
    output, in_tok, out_tok = run_news_agent(state["company_name"])
    input_tokens, output_tokens = _accumulate(state, in_tok, out_tok)
    return {
        **state,
        "news_output": output,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    }


def personnel_node(state: BriefState) -> BriefState:
    """Run personnel specialist agent."""
    log.info("Running Personnel agent...")
    output, in_tok, out_tok = run_personnel_agent(state["company_name"])
    input_tokens, output_tokens = _accumulate(state, in_tok, out_tok)
    return {
        **state,
        "personnel_output": output,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    }


def competitive_node(state: BriefState) -> BriefState:
    """Run competitive specialist agent."""
    log.info("Running Competitive agent...")
    output, in_tok, out_tok = run_competitive_agent(state["company_name"])
    input_tokens, output_tokens = _accumulate(state, in_tok, out_tok)
    return {
        **state,
        "competitive_output": output,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    }


# ---------------------------------------------------------------------------
# Synthesis Node
# ---------------------------------------------------------------------------


def synthesis_node(state: BriefState) -> BriefState:
    """Synthesize all agent outputs into final brief."""
    log.info("Synthesizing final brief...")
    llm = get_llm(temperature=0.3)

    # Computed before synthesis so the model is told which dimensions have no
    # evidence, rather than being left to infer it from empty analyses.
    confidence = compute_confidence(state["company_name"])
    empty_sections = _dimensions_without_evidence(confidence)
    no_data_note = (
        "\nDIMENSIONS WITH NO COLLECTED DATA: "
        + ", ".join(empty_sections)
        + f".\nFor these sections write exactly '{UNKNOWN_LINE}' and nothing "
        "else. Do not describe the company from general knowledge.\n"
        if empty_sections
        else ""
    )

    prompt = f"""Synthesize a vendor intelligence brief from the specialist analyses below.
{no_data_note}

Company: {state["company_name"]}

FINANCIAL ANALYSIS:
{state.get("financial_output", "No data")}

TECHNOLOGY ANALYSIS:
{state.get("technology_output", "No data")}

NEWS ANALYSIS:
{state.get("news_output", "No data")}

PERSONNEL ANALYSIS:
{state.get("personnel_output", "No data")}

COMPETITIVE ANALYSIS:
{state.get("competitive_output", "No data")}

CRITICAL WRITING RULES — this brief is for procurement decisions, so it must be
SPECIFIC and EVIDENCE-BACKED, not generic:
1. Every sentence must reference a CONCRETE fact from the analyses above:
   an exact dollar amount, a date, a count (e.g. "8 GitHub releases"), a named
   competitor, a specific product/paper name, or a named person.
2. Do NOT write generic filler that could apply to any company (e.g. "a
   prominent player facing regulatory challenges"). If a sentence would be true
   of any AI vendor, delete it.
3. If a dimension has no supporting data, write "UNKNOWN — no data collected"
   rather than inventing plausible-sounding prose. Never guess.
4. Prefer numbers and dates over adjectives. "Raised $450M in March 2026" beats
   "well-funded". Cite the specifics the specialists surfaced.

Produce a structured brief with these exact sections:

VENDOR INTELLIGENCE BRIEF: {state["company_name"]}

FINANCIAL HEALTH: [score/100 or UNKNOWN]
[2-3 sentences citing specific funding amounts, dates, filings, or distress signals]

TECHNOLOGY MOMENTUM: [score/100 or UNKNOWN]
[2-3 sentences citing specific repos, release counts, or named research papers]

NEWS & SENTIMENT: [positive/neutral/negative]
[2-3 sentences citing specific recent headlines/events with dates]

PERSONNEL STABILITY: [score/100 or UNKNOWN]
[2-3 sentences citing specific named executive changes and dates]

COMPETITIVE POSITION:
[2-3 sentences naming specific competitors and how the company is positioned vs them]

EXECUTIVE SUMMARY:
Recommendation: [Recommended / Recommended with caution / Not recommended / Insufficient data]
Write this as a procurement decision, following this structure exactly:
- Verdict: one sentence stating the recommendation and the single biggest
  reason for it, citing one specific fact (a number, date, or named event).
- Strengths: the 2 strongest reasons to buy, each tied to a concrete figure,
  date, or name (e.g. "$3.5B round on 2026-07-04", "75 GitHub releases in 90 days").
- Risks: the 1-2 most material concerns, each tied to a specific event or gap
  (e.g. "Microsoft dropped Anthropic from its products on 2026-07-08", or
  "no personnel data collected — leadership stability unverified").
- Next step: what the buyer should verify or monitor before committing.
Hard rules for this section: do NOT restate the section scores as prose. Do NOT
use vague phrases like "promising outlook", "well positioned", "strong market
presence", "compelling option", or "committed to responsible AI" — every clause
must carry a concrete, checkable fact. If evidence is thin, say so plainly.

DATA SOURCES: SEC EDGAR, GitHub, ArXiv, Google News, Neo4j competitive graph"""

    response = llm.invoke(prompt)
    brief = response.content if hasattr(response, "content") else str(response)

    usage = getattr(response, "usage_metadata", None) or {}
    input_tokens, output_tokens = _accumulate(
        state, usage.get("input_tokens", 0), usage.get("output_tokens", 0)
    )

    # The prompt asks for UNKNOWN on empty dimensions; this guarantees it.
    brief = _enforce_unknown_sections(brief, confidence)
    brief = _append_confidence_section(brief, confidence)

    return {
        **state,
        "brief": brief,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "confidence": confidence,
        "needs_review": confidence["needs_review"],
    }


# Brief section -> the confidence dimension whose evidence backs it.
_SECTION_DIMENSIONS = {
    "FINANCIAL HEALTH": "financial",
    "TECHNOLOGY MOMENTUM": "technology",
    "NEWS & SENTIMENT": "news",
    "PERSONNEL STABILITY": "personnel",
    "COMPETITIVE POSITION": "competitive",
}
_SECTION_NAMES = list(_SECTION_DIMENSIONS) + ["EXECUTIVE SUMMARY", "DATA SOURCES"]

UNKNOWN_LINE = "UNKNOWN — no data collected"


def _dimensions_without_evidence(confidence: dict) -> list[str]:
    """Dimensions that have no evidence behind them, by section name."""
    empty = []
    for section, dimension in _SECTION_DIMENSIONS.items():
        info = confidence["dimensions"].get(dimension) or {}
        if info.get("level") == "unknown" or not info.get("evidence_count"):
            empty.append(section)
    return empty


def _header_match(brief: str, name: str):
    return re.search(rf"\*{{0,2}}{re.escape(name)}\*{{0,2}}\s*:?\**", brief)


def _enforce_unknown_sections(brief: str, confidence: dict) -> str:
    """Force sections with no evidence to say UNKNOWN.

    Rule 3 of the synthesis prompt already asks for this, but a prompt is a
    request, not a guarantee: when the Neo4j graph went offline the model
    filled COMPETITIVE POSITION with generic prose ("a prominent player in the
    AI development space") rather than admitting it had nothing. Enforcing it
    here makes the honest answer structural instead of hoped-for.
    """
    for section in _dimensions_without_evidence(confidence):
        header = _header_match(brief, section)
        if not header:
            continue

        body_start = header.end()
        following = [
            body_start + m.start()
            for other in _SECTION_NAMES
            if other != section
            for m in [_header_match(brief[body_start:], other)]
            if m
        ]
        body_end = min(following) if following else len(brief)

        if UNKNOWN_LINE.split("—")[0].strip().lower() in brief[body_start:body_end].lower():
            continue  # the model already said UNKNOWN, leave its wording alone

        brief = brief[:body_start] + f"\n{UNKNOWN_LINE}\n\n" + brief[body_end:]

    return brief


def _append_confidence_section(brief: str, confidence: dict) -> str:
    """Append a human-readable DATA CONFIDENCE section to the brief text."""
    lines = ["", "DATA CONFIDENCE:"]
    anomalies = confidence.get("anomalies", [])
    if confidence["needs_review"]:
        reason = "thin evidence in one or more dimensions"
        if anomalies:
            reason = "data-quality anomalies detected"
        lines.append(
            f"⚠ Overall: {confidence['overall'].upper()} — flagged for human "
            f"review ({reason})."
        )
        for a in anomalies:
            lines.append(f"    • {a}")
    else:
        lines.append(
            f"Overall: {confidence['overall'].upper()} — sufficient evidence "
            "across all dimensions."
        )
    for dim, info in confidence["dimensions"].items():
        if info["level"] == "unknown":
            detail = "data source unavailable"
        else:
            detail = f"{info['evidence_count']} signals"
        lines.append(f"  - {dim.capitalize()}: {info['level']} ({detail})")
    return brief + "\n" + "\n".join(lines)


# ---------------------------------------------------------------------------
# Router Function
# ---------------------------------------------------------------------------


def route_next(state: BriefState) -> Literal[
    "financial", "technology", "news", "personnel", "competitive", "synthesize"
]:
    """Route to the next node based on supervisor decision."""
    return state["next_agent"]


# ---------------------------------------------------------------------------
# Build the Graph
# ---------------------------------------------------------------------------


def build_graph():
    """Build and compile the LangGraph StateGraph."""
    graph = StateGraph(BriefState)

    # Add all nodes
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("financial", financial_node)
    graph.add_node("technology", technology_node)
    graph.add_node("news", news_node)
    graph.add_node("personnel", personnel_node)
    graph.add_node("competitive", competitive_node)
    graph.add_node("synthesize", synthesis_node)

    # Entry point
    graph.add_edge(START, "supervisor")

    # Supervisor routes to agents or synthesis
    graph.add_conditional_edges(
        "supervisor",
        route_next,
        {
            "financial": "financial",
            "technology": "technology",
            "news": "news",
            "personnel": "personnel",
            "competitive": "competitive",
            "synthesize": "synthesize",
        },
    )

    # All agents return to supervisor for next decision
    graph.add_edge("financial", "supervisor")
    graph.add_edge("technology", "supervisor")
    graph.add_edge("news", "supervisor")
    graph.add_edge("personnel", "supervisor")
    graph.add_edge("competitive", "supervisor")

    # Synthesis ends the graph
    graph.add_edge("synthesize", END)

    return graph.compile()


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------


def generate_brief(company_name: str) -> dict:
    """Generate a vendor intelligence brief using LangGraph.

    Returns a dict with:
      - `brief`: the brief text (including the DATA CONFIDENCE section)
      - `confidence`: per-dimension confidence dict from compute_confidence()
      - `needs_review`: bool — True when a human should review before it ships
      - `review_status`: "needs_review" or "auto_ok"
    """
    log.info(f"{'='*70}")
    log.info(f"Generating intelligence brief: {company_name}")
    log.info(f"{'='*70}\n")

    graph = build_graph()
    wall_start = time.monotonic()

    # Initialize state
    initial_state = BriefState(
        company_name=company_name,
        messages=[],
        financial_output="",
        technology_output="",
        news_output="",
        personnel_output="",
        competitive_output="",
        next_agent="",
        brief="",
        input_tokens=0,
        output_tokens=0,
        confidence={},
        needs_review=False,
    )

    # Execute the graph
    final_state = graph.invoke(initial_state, config=trace_config(company_name) or None)

    elapsed = time.monotonic() - wall_start
    minutes, seconds = divmod(int(elapsed), 60)
    time_str = f"{minutes}m {seconds}s" if minutes else f"{seconds}s"

    # Print final brief
    log.info(f"{'='*70}")
    log.info(final_state["brief"])
    log.info(f"{'='*70}")
    if final_state.get("needs_review"):
        conf = final_state.get("confidence", {})
        log.info(f"⚠ REVIEW STATUS: needs_review (overall confidence: "
              f"{conf.get('overall', 'unknown')})")
    else:
        log.info("REVIEW STATUS: auto_ok")
    log.info(f"Total time: {time_str}\n")

    # Flush all pending traces to Langfuse
    flush_traces()

    # Log real cost, computed from actual token usage returned by Bedrock on
    # every LLM call (5 specialists + supervisor routing + synthesis).
    input_tokens = final_state.get("input_tokens", 0)
    output_tokens = final_state.get("output_tokens", 0)
    cost_cents = (
        input_tokens / 1_000_000 * NOVA_MICRO_INPUT_PRICE_PER_1M
        + output_tokens / 1_000_000 * NOVA_MICRO_OUTPUT_PRICE_PER_1M
    ) * 100

    log.info(
        f"Tokens used: {input_tokens} in / {output_tokens} out "
        f"(${cost_cents / 100:.6f})"
    )

    try:
        log_brief_cost(
            company_name=company_name,
            cost_cents=cost_cents,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            model="us.amazon.nova-micro-v1:0",
        )
    except Exception as e:
        log.warning("Could not log brief cost: %s", e)

    needs_review = final_state.get("needs_review", False)
    return {
        "brief": final_state["brief"],
        "confidence": final_state.get("confidence", {}),
        "needs_review": needs_review,
        "review_status": "needs_review" if needs_review else "auto_ok",
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    company = sys.argv[1] if len(sys.argv) > 1 else "Cohere"
    generate_brief(company)
