"""
CAPSTONE #2 · Conversational Financial Statement Analyzer  (starter kit)

Who uses it : a credit analyst in Meridian's corporate banking team
What it does: answers questions on two borrowers' financials (Kaveri Textiles, Sahyadri Foods),
              computes ratios WITH CODE (never in the model's head), shows trends, reads the annual
              report notes, cites every figure, and sends red-flag reports to a senior analyst for approval.
How         : a TEAM OF 3 AGENTS, like the Level 3 complaint desk:
                🧭 supervisor     — decides which analyst works next, and when to stop
                📊 numbers analyst — figures, ratios, trends (tools that calculate with code)
                📄 notes reader    — the annual report: auditor, covenants, related parties
              then ✍️ a writer turns their findings into one cited answer.
Data        : data/financials.csv (3 years, Rs crore) + data/notes/*.md (annual report extracts)

Run it      : python day3/labs/lab7_capstone.py --kit p2_fin_statements      (tests + your code)
UI          : streamlit run day3/capstone/ui.py --server.port 8502           (chat + approval buttons)

YOUR TODOs (Copilot prompts are in day3/capstone/PROMPTS.md, section #2):
   TODO 1  compute_ratio(): add "interest_coverage" = EBITDA / Interest
   TODO 2  needs_review(): red-flag reports must be approved by a senior analyst
   TODO 3  guard_check(): every number in the answer must come from the statements (no made-up figures)
   BONUS   compare_companies tool: side-by-side table for both companies
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path
from typing import Literal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from langchain_core.tools import tool                       # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver       # noqa: E402
from langgraph.graph import END, START, StateGraph          # noqa: E402
from pydantic import BaseModel, Field                       # noqa: E402

import json                                                 # noqa: E402
import operator                                             # noqa: E402
from typing import Annotated                                # noqa: E402

from langchain.agents import create_agent                   # noqa: E402
from pydantic import create_model                           # noqa: E402

from _shared.lc import chat_model                           # noqa: E402
from kitbase import (KitState, human_review, log, make_finalize, make_guardrail, make_refuse,  # noqa: E402
                     make_route_review, make_understand, numbers_in, route_scope)

HERE = Path(__file__).parent
KIT = {"no": 2, "title": "Financial Statement Analyzer", "user": "Credit analyst, Meridian corporate banking",
       "scope": "questions about the financial statements of Kaveri Textiles and Sahyadri Foods",
       "samples": ["What was Kaveri Textiles' revenue in FY26?",
                   "What is Kaveri's interest coverage ratio in FY26?",
                   "Prepare a red-flag summary on Kaveri Textiles for FY26 for our credit committee.",
                   "Is there anything in Kaveri's auditor report we should worry about?",
                   "Compare Kaveri and Sahyadri on current ratio, debt to equity and net margin for FY26."]}
NAMES = {"KAVERI": "Kaveri Textiles Ltd", "SAHYADRI": "Sahyadri Foods Ltd"}
YEARS = ["FY24", "FY25", "FY26"]

# ─────────────────────────── data ───────────────────────────
FIN = {}
for r in csv.DictReader(open(HERE / "data" / "financials.csv", encoding="utf-8")):
    FIN[(r["company"], r["year"], r["item"].lower())] = float(r["value_rs_crore"])
NOTES = []
for f in sorted((HERE / "data" / "notes").glob("*.md")):
    co = f.name.split("_")[0]
    for sec in re.split(r"\n## ", f.read_text(encoding="utf-8"))[1:]:
        title, _, body = sec.partition("\n")
        NOTES.append({"company": co, "id": f"N:{co}:{title.strip()}", "text": body.strip()})


def fig(co, year, item):
    return FIN.get((co.upper(), year.upper(), item.lower()))


def fmt(x):
    return f"{x:,.0f}" if abs(x) >= 100 else f"{x:,.2f}"


# ─────────────────────────── tools (the agent calls these; numbers come from CODE) ───────────────────────────
@tool
def get_figure(company: str, item: str, year: str) -> str:
    """One figure from the financial statements. company: KAVERI or SAHYADRI. item: Revenue, EBITDA, Interest,
    Net Profit, Current Assets, Current Liabilities, Total Debt, Equity, Cash, Operating Cash Flow, Capex. year: FY24, FY25 or FY26."""
    v = fig(company, year, item)
    if v is None:
        return f"No figure for {company} {item} {year}."
    return f"{company.upper()} {year.upper()} {item} = {fmt(v)} Rs crore [F:{company.upper()}:{year.upper()}:{item}]"


def ratio_value(co, ratio, year):
    """Returns (value, formula text) or (None, reason). Used by the tool AND by the rules in analyse()."""
    g = lambda item: fig(co, year, item)
    if ratio == "current_ratio":
        return g("current assets") / g("current liabilities"), f"Current Assets {fmt(g('current assets'))} / Current Liabilities {fmt(g('current liabilities'))}"
    if ratio == "debt_to_equity":
        return g("total debt") / g("equity"), f"Total Debt {fmt(g('total debt'))} / Equity {fmt(g('equity'))}"
    if ratio == "net_margin":
        return g("net profit") / g("revenue") * 100, f"Net Profit {fmt(g('net profit'))} / Revenue {fmt(g('revenue'))} x 100 (%)"
    # ✏️ TODO 1: add "interest_coverage" = EBITDA / Interest (how many times profit covers interest).
    #    Copy the pattern of the lines above. Below 2.0 is a red flag for a lender.
    return None, f"ratio '{ratio}' is not implemented yet"


@tool
def compute_ratio(company: str, ratio: str, year: str) -> str:
    """Compute a financial ratio with code. ratio: current_ratio, debt_to_equity, net_margin or interest_coverage.
    company: KAVERI or SAHYADRI. year: FY24, FY25 or FY26."""
    v, how = ratio_value(company.upper(), ratio, year.upper())
    if v is None:
        return how
    return f"{company.upper()} {year.upper()} {ratio} = {v:.2f}{'%' if ratio == 'net_margin' else ''} ({how}) [R:{company.upper()}:{year.upper()}:{ratio}]"


@tool
def trend(company: str, item: str) -> str:
    """How one item changed over FY24, FY25 and FY26, with the % change each year."""
    vals = [fig(company, y, item) for y in YEARS]
    if None in vals:
        return f"No data for {company} {item}."
    parts = [f"FY24 {fmt(vals[0])}"] + [f"{y} {fmt(v)} ({(v - p) / abs(p) * 100:+.1f}%)" for y, p, v in zip(YEARS[1:], vals, vals[1:])]
    return f"{company.upper()} {item}: " + " → ".join(parts) + f" [T:{company.upper()}:{item}]"


@tool
def search_notes(company: str, query: str) -> str:
    """Search the annual report notes (auditor's report, loan covenants, related parties, management discussion) of one company."""
    q = set(re.findall(r"[a-z]{4,}", query.lower()))
    hits = sorted((n for n in NOTES if n["company"] == company.upper()),
                  key=lambda n: -len(q & set(re.findall(r"[a-z]{4,}", (n["id"] + " " + n["text"]).lower()))))[:2]
    return "\n".join(f"[{n['id']}] {n['text']}" for n in hits) or "No notes found."


# ★ BONUS: write a tool compare_companies(ratios: list[str], year: str) -> str that returns a small
#   markdown table with both companies side by side (use ratio_value), and add it to NUMBER_TOOLS.
NUMBER_TOOLS = [get_figure, compute_ratio, trend]      # the numbers analyst's tools
NOTE_TOOLS = [search_notes]                            # the notes reader's tools
TOOLS = NUMBER_TOOLS + NOTE_TOOLS


# ─────────────────────────── 1. understand ───────────────────────────
class Intent(BaseModel):
    in_scope: bool = Field(description="true only if the request is about the financial statements, ratios or annual report of Kaveri Textiles or Sahyadri Foods")
    companies: list[Literal["KAVERI", "SAHYADRI"]] = Field(description="companies mentioned")
    year: Literal["FY24", "FY25", "FY26"] = Field("FY26", description="financial year; FY26 if not said")
    task: Literal["figure", "ratio", "trend", "red_flags", "compare", "narrative"] = Field(
        description="red_flags = a risk / red-flag report or credit memo; compare = both companies side by side")


understand = make_understand(Intent, "Classify a credit analyst's request about two borrowers: Kaveri Textiles (KAVERI) and Sahyadri Foods (SAHYADRI).")


# ─────────────────────────── 2. analyse: rules, no LLM ───────────────────────────
def analyse(s: KitState):
    it = s["intent"]
    year = it.get("year") or "FY26"
    facts = {"year": year, "companies": {}}
    cos = it.get("companies") or [c for c in NAMES if c.lower() in s["request"].lower()] or ["KAVERI"]
    for co in cos:
        ratios, flags = {}, []
        for r in ("current_ratio", "debt_to_equity", "net_margin", "interest_coverage"):
            v, _ = ratio_value(co, r, year)
            if v is not None:
                ratios[r] = round(v, 2)
        if ratios.get("current_ratio", 9) < 1:
            flags.append(f"current ratio {ratios['current_ratio']} below 1.0")
        if ratios.get("debt_to_equity", 0) > 1.5:
            flags.append(f"debt to equity {ratios['debt_to_equity']} above 1.5")
        if ratios.get("interest_coverage", 9) < 2:
            flags.append(f"interest coverage {ratios['interest_coverage']} below 2.0")
        if (fig(co, year, "operating cash flow") or 0) < 0:
            flags.append("negative operating cash flow")
        if (fig(co, year, "net profit") or 0) < 0:
            flags.append("net loss")
        facts["companies"][co] = {"name": NAMES[co], "ratios": ratios, "red_flags": flags}
    n = sum(len(c["red_flags"]) for c in facts["companies"].values())
    return {"facts": facts, "audit": log("analyse", f"{n} red flags from the rules")}


# ─────────────────────────── 3. work: a TEAM of agents ───────────────────────────
class P2State(KitState, total=False):
    findings: Annotated[list, operator.add]     # each specialist ADDS its findings (shared state)
    route_log: Annotated[list, operator.add]    # who the supervisor picked, and why
    next: str


SPECIALIST_RULES = ("\nAfter every figure, copy its source tag from the tool result, like [F:KAVERI:FY26:Revenue], "
                    "[R:KAVERI:FY26:current_ratio] or [N:KAVERI:...]. Use only what the tools return. "
                    "Reply to the supervisor in at most 5 short lines.")
NUMBERS_AGENT = create_agent(chat_model(max_tokens=350), tools=NUMBER_TOOLS, system_prompt=(
    "You are the NUMBERS ANALYST in a credit team. Get figures with get_figure, ratios with compute_ratio and "
    "changes over years with trend. Never calculate in your head." + SPECIALIST_RULES))
NOTES_AGENT = create_agent(chat_model(max_tokens=350), tools=NOTE_TOOLS, system_prompt=(
    "You are the NOTES READER in a credit team. Read the annual report notes with search_notes: auditor's report, "
    "loan covenants, related party transactions, management discussion. Report risks in plain words." + SPECIALIST_RULES))

TEAM = {  # the supervisor only knows these, by their descriptions
    "numbers": "figures, ratios (current ratio, debt to equity, net margin, interest coverage) and trends from the statements",
    "notes": "the annual report text: auditor's remarks, loan covenants, related parties, management discussion",
}
AGENTS = {"numbers": NUMBERS_AGENT, "notes": NOTES_AGENT}
MAX_STEPS = 3


def supervisor(s: P2State):
    done = [f["agent"] for f in s.get("findings", [])]
    if len(done) >= MAX_STEPS:
        return {"next": "FINISH", "route_log": [("FINISH", "step limit")]}
    Route = create_model("Route", next=(Literal[tuple(list(TEAM) + ["FINISH"])], Field(description="next analyst, or FINISH")),
                         reason=(str, Field(description="why, in under 12 words")))
    team = "\n".join(f"- {k}: {v}" for k, v in TEAM.items())
    notes = "\n".join(f"[{f['agent']}] {f['finding']}" for f in s.get("findings", [])) or "(none yet)"
    r = chat_model(max_tokens=80).with_structured_output(Route).invoke(
        f"You lead a credit analysis team at Meridian Retail Bank. Your analysts:\n{team}\n\n"
        f"Request: {s['request']}\nTask type: {s['intent'].get('task')}\n\nFindings so far:\n{notes}\n"
        f"Already consulted: {', '.join(done) or 'nobody'}\n\n"
        "Pick the ONE analyst still needed. A red-flag report needs BOTH numbers and notes. "
        "Do not ask the same analyst twice. Pick FINISH when the findings answer the request.")
    nxt = "FINISH" if r.next in done else r.next
    return {"next": nxt, "route_log": [(nxt, r.reason)], "audit": log("supervisor", f"→ {nxt} ({r.reason})")}


def run_analyst(name):
    def node(s: P2State):
        task = (f"Request: {s['request']}\nRules engine facts (trust these): "
                f"{json.dumps(s.get('facts', {}), default=str)[:2500]}")
        out = AGENTS[name].invoke({"messages": [{"role": "user", "content": task}]}, {"recursion_limit": 12})
        msgs = out["messages"]
        used = [m.name for m in msgs if m.type == "tool"]
        return {"findings": [{"agent": name, "finding": msgs[-1].content, "tools": used}],
                "tools_used": used, "evidence": [m.content[:400] for m in msgs if m.type == "tool"],
                "audit": log(name, f"used {used or 'no tools'}")}
    return node


def writer(s: P2State):
    notes = "\n".join(f"[{f['agent']}] {f['finding']}" for f in s.get("findings", []))
    text = chat_model(max_tokens=450).invoke(
        "You write for a credit analyst at Meridian Retail Bank. Answer the request using ONLY these findings. "
        "Keep every number exactly as written and keep its source tag in brackets. "
        "At most 8 short lines or a small table.\n\n"
        f"Request: {s['request']}\n\nFindings:\n{notes or '(none)'}").content
    return {"draft": text, "audit": log("writer", "combined the findings")}


# ─────────────────────────── 4. guardrail ───────────────────────────
def guard_check(answer: str, s: KitState) -> list[str]:
    """Return a list of problems (empty = OK).
    ✏️ TODO 3: every number in the answer must appear in the evidence (tool results) or the facts.
       Use numbers_in(answer) and numbers_in(" ".join(s.get("evidence", [])) + str(s.get("facts", ""))).
       Allow a small rounding difference (1%). Return e.g. ["number not in the statements: 1540"]."""
    return []


guardrail = make_guardrail(guard_check)


# ─────────────────────────── 5. who must approve? ───────────────────────────
def needs_review(s: KitState) -> bool:
    """✏️ TODO 2: a red-flag report (intent task == "red_flags") goes to a senior credit analyst before it is shared.
    (Answers with guardrail flags always go to review — kitbase does that for you.)"""
    return False


def bonus_outputs(s: KitState) -> dict:
    return {}


refuse = make_refuse(KIT["scope"])
finalize = make_finalize("AI-generated from the FY24–FY26 statements and annual report extracts. Check before any credit decision.", bonus_outputs)


# ─────────────────────────── the graph ───────────────────────────
def build_graph(checkpointer=None):
    g = StateGraph(P2State)
    for name, fn in [("understand", understand), ("refuse", refuse), ("analyse", analyse), ("supervisor", supervisor),
                     ("writer", writer), ("guardrail", guardrail), ("human_review", human_review), ("finalize", finalize)]:
        g.add_node(name, fn)
    for name in TEAM:                                    # one node per analyst agent; each reports back
        g.add_node(name, run_analyst(name))
        g.add_edge(name, "supervisor")
    g.add_edge(START, "understand")
    g.add_conditional_edges("understand", route_scope, ["analyse", "refuse"])
    g.add_edge("refuse", END)
    g.add_edge("analyse", "supervisor")
    g.add_conditional_edges("supervisor", lambda s: "writer" if s["next"] == "FINISH" else s["next"], list(TEAM) + ["writer"])
    g.add_edge("writer", "guardrail")
    g.add_conditional_edges("guardrail", make_route_review(needs_review), ["human_review", "finalize"])
    g.add_edge("human_review", "finalize")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())
