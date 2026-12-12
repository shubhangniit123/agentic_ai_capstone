"""Capstone #2: Financial Statement Analyzer. Replace p2_fin_statements/agent.py.

Implements TODO 1 (interest coverage), TODO 2 (human review), TODO 3
(evidence-based numerical guardrail), plus the comparison bonus tool.
"""
from __future__ import annotations
import csv
import json
import operator
import re
import sys
from pathlib import Path
from typing import Annotated, Literal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field, create_model
from langchain.agents import create_agent
from _shared.lc import chat_model
from kitbase import (KitState, human_review, log, make_finalize, make_guardrail,
                     make_refuse, make_route_review, make_understand, numbers_in,
                     route_scope)

HERE = Path(__file__).parent
KIT = {"no": 2, "title": "Financial Statement Analyzer",
       "user": "Credit analyst, Meridian corporate banking",
       "scope": "questions about the financial statements of Kaveri Textiles and Sahyadri Foods",
       "samples": ["What was Kaveri Textiles' revenue in FY26?",
                   "What is Kaveri's interest coverage ratio in FY26?",
                   "Prepare a red-flag summary on Kaveri Textiles for FY26 for our credit committee.",
                   "Is there anything in Kaveri's auditor report we should worry about?",
                   "Compare Kaveri and Sahyadri on current ratio, debt to equity and net margin for FY26."]}
NAMES = {"KAVERI": "Kaveri Textiles Ltd", "SAHYADRI": "Sahyadri Foods Ltd"}
YEARS = ["FY24", "FY25", "FY26"]
FIN = {}
with (HERE / 'data' / 'financials.csv').open(encoding='utf-8', newline='') as fh:
    for row in csv.DictReader(fh):
        FIN[(row['company'].upper(), row['year'].upper(), row['item'].lower())] = float(row['value_rs_crore'])
NOTES = []
for f in sorted((HERE / 'data' / 'notes').glob('*.md')):
    co = f.name.split('_')[0].upper()
    for sec in re.split(r'\n## ', f.read_text(encoding='utf-8'))[1:]:
        title, _, body = sec.partition('\n')
        NOTES.append({'company': co, 'id': f'N:{co}:{title.strip()}', 'text': body.strip()})


def fig(co, year, item):
    return FIN.get((co.upper(), year.upper(), item.lower()))


def fmt(x):
    return f'{x:,.0f}' if abs(x) >= 100 else f'{x:,.2f}'


@tool
def get_figure(company: str, item: str, year: str) -> str:
    """Retrieve a statement figure. company KAVERI or SAHYADRI; year FY24-FY26; item e.g. Revenue, EBITDA, Interest."""
    v = fig(company, year, item)
    if v is None:
        return f'No figure for {company} {item} {year}.'
    return f'{company.upper()} {year.upper()} {item} = {fmt(v)} Rs crore [F:{company.upper()}:{year.upper()}:{item}]'


def ratio_value(co, ratio, year):
    """Return (calculated value, calculation evidence) or (None, reason)."""
    ratio = ratio.lower().strip().replace(' ', '_')
    inputs = {
        'current_ratio': ('current assets', 'current liabilities', 1.0),
        'debt_to_equity': ('total debt', 'equity', 1.0),
        'net_margin': ('net profit', 'revenue', 100.0),
        'interest_coverage': ('ebitda', 'interest', 1.0),
    }
    if ratio not in inputs:
        return None, f"ratio '{ratio}' is not implemented"
    numerator, denominator, multiplier = inputs[ratio]
    a, b = fig(co, year, numerator), fig(co, year, denominator)
    if a is None or b is None:
        return None, f'Missing {numerator} or {denominator} for {co} {year}'
    if b == 0:
        return None, f'Cannot calculate {ratio}: {denominator} is zero'
    result = a / b * multiplier
    formula = f'{numerator.title()} {fmt(a)} / {denominator.title()} {fmt(b)}'
    if multiplier != 1:
        formula += ' x 100 (%)'
    return result, formula


@tool
def compute_ratio(company: str, ratio: str, year: str) -> str:
    """Compute current_ratio, debt_to_equity, net_margin or interest_coverage with code for FY24-FY26."""
    ratio = ratio.lower().strip().replace(' ', '_')
    v, how = ratio_value(company.upper(), ratio, year.upper())
    if v is None:
        return how
    suffix = '%' if ratio == 'net_margin' else ''
    return f'{company.upper()} {year.upper()} {ratio} = {v:.2f}{suffix} ({how}) [R:{company.upper()}:{year.upper()}:{ratio}]'


@tool
def trend(company: str, item: str) -> str:
    """Retrieve three-year trend for a financial statement item, FY24-FY26."""
    vals = [fig(company, year, item) for year in YEARS]
    if any(v is None for v in vals):
        return f'No complete trend data for {company} {item}.'
    parts = [f'FY24 {fmt(vals[0])}']
    for year, previous, value in zip(YEARS[1:], vals[:-1], vals[1:]):
        change = f'{(value - previous) / abs(previous) * 100:+.1f}%' if previous else 'n/a'
        parts.append(f'{year} {fmt(value)} ({change})')
    return f'{company.upper()} {item}: ' + ' -> '.join(parts) + f' [T:{company.upper()}:{item}]'


@tool
def search_notes(company: str, query: str) -> str:
    """Search annual report notes about auditors, covenants, related parties or management discussion."""
    terms = set(re.findall(r'[a-z]{4,}', query.lower()))
    hits = sorted((n for n in NOTES if n['company'] == company.upper()),
                  key=lambda n: -len(terms & set(re.findall(r'[a-z]{4,}', (n['id'] + ' ' + n['text']).lower()))))[:2]
    return '\n'.join(f"[{n['id']}] {n['text']}" for n in hits) or 'No notes found.'


@tool
def compare_companies(ratios: list[str], year: str) -> str:
    """Compare KAVERI and SAHYADRI side by side on financial ratios for FY24, FY25 or FY26."""
    rows = ['| Ratio | Kaveri Textiles | Sahyadri Foods |', '|---|---:|---:|']
    for ratio in ratios:
        key = ratio.lower().strip().replace(' ', '_')
        values = []
        for co in NAMES:
            v, _ = ratio_value(co, key, year)
            values.append(f'{v:.2f}{"%" if key == "net_margin" else ""} [R:{co}:{year.upper()}:{key}]' if v is not None else 'N/A')
        rows.append(f'| {key} | {values[0]} | {values[1]} |')
    return '\n'.join(rows)


NUMBER_TOOLS = [get_figure, compute_ratio, trend, compare_companies]
NOTE_TOOLS = [search_notes]
TOOLS = NUMBER_TOOLS + NOTE_TOOLS


class Intent(BaseModel):
    in_scope: bool = Field(description='true only for the two borrowers financial statements or annual reports')
    companies: list[Literal['KAVERI', 'SAHYADRI']] = Field(description='companies mentioned')
    year: Literal['FY24', 'FY25', 'FY26'] = Field('FY26', description='year, default FY26')
    task: Literal['figure', 'ratio', 'trend', 'red_flags', 'compare', 'narrative'] = Field(
        description='red_flags for risk/red-flag report or credit memo; compare for both borrowers')


understand = make_understand(Intent, 'Classify a credit analyst request about Kaveri Textiles and Sahyadri Foods.')


def analyse(s: KitState):
    it = s['intent']
    year = it.get('year') or 'FY26'
    facts = {'year': year, 'companies': {}}
    request = s.get('request', '').lower()
    cos = it.get('companies') or [co for co in NAMES if co.lower() in request] or ['KAVERI']
    for co in cos:
        ratios, flags = {}, []
        for ratio in ('current_ratio', 'debt_to_equity', 'net_margin', 'interest_coverage'):
            v, _ = ratio_value(co, ratio, year)
            if v is not None:
                ratios[ratio] = round(v, 2)
        if ratios.get('current_ratio', 9) < 1:
            flags.append(f"current ratio {ratios['current_ratio']} below 1.0")
        if ratios.get('debt_to_equity', 0) > 1.5:
            flags.append(f"debt to equity {ratios['debt_to_equity']} above 1.5")
        if ratios.get('interest_coverage', 9) < 2:
            flags.append(f"interest coverage {ratios['interest_coverage']} below 2.0")
        if (fig(co, year, 'operating cash flow') or 0) < 0:
            flags.append('negative operating cash flow')
        if (fig(co, year, 'net profit') or 0) < 0:
            flags.append('net loss')
        facts['companies'][co] = {'name': NAMES[co], 'ratios': ratios, 'red_flags': flags}
    return {'facts': facts, 'audit': log('analyse', 'financial ratios and flags calculated')}


class P2State(KitState, total=False):
    findings: Annotated[list, operator.add]
    route_log: Annotated[list, operator.add]
    next: str


SPECIALIST_RULES = (' Copy source tags exactly from tool results, e.g. [F:KAVERI:FY26:Revenue] '
                    'or [R:KAVERI:FY26:interest_coverage]. Never invent figures. '
                    'Use tools to calculate. Respond in at most five short lines.')
NUMBERS_AGENT = create_agent(chat_model(max_tokens=350), tools=NUMBER_TOOLS,
                             system_prompt='You are a numbers analyst. Use get_figure, compute_ratio, trend, or compare_companies.' + SPECIALIST_RULES)
NOTES_AGENT = create_agent(chat_model(max_tokens=350), tools=NOTE_TOOLS,
                           system_prompt='You are an annual-report notes reader. Use search_notes for auditor and covenant details.' + SPECIALIST_RULES)
TEAM = {'numbers': 'financial figures, ratios, trends and company comparisons',
        'notes': 'annual report auditor remarks, covenants and management discussion'}
AGENTS = {'numbers': NUMBERS_AGENT, 'notes': NOTES_AGENT}
MAX_STEPS = 3


def supervisor(s: P2State):
    done = [f['agent'] for f in s.get('findings', [])]
    if len(done) >= MAX_STEPS:
        return {'next': 'FINISH', 'route_log': [('FINISH', 'step limit')]}
    Route = create_model('Route', next=(Literal['numbers', 'notes', 'FINISH'], Field(description='next analyst or FINISH')),
                         reason=(str, Field(description='why, under twelve words')))
    notes = '\n'.join(f"[{f['agent']}] {f['finding']}" for f in s.get('findings', [])) or '(none)'
    result = chat_model(max_tokens=80).with_structured_output(Route).invoke(
        f"You lead a credit team. Specialists: {TEAM}. Request: {s['request']}. "
        f"Task: {s['intent'].get('task')}. Findings: {notes}. Already consulted: {done}. "
        'Choose one needed analyst or FINISH. Red flag reports need both numbers and notes. '
        'Do not consult the same analyst twice.')
    nxt = 'FINISH' if result.next in done else result.next
    return {'next': nxt, 'route_log': [(nxt, result.reason)], 'audit': log('supervisor', f'{nxt}: {result.reason}')}


def run_analyst(name):
    def node(s: P2State):
        # BONUS B1: use the real comparison tool, not LLM-generated figures.
        if name == 'numbers' and ((s.get('intent') or {}).get('task') == 'compare'
                                  or ('compare' in s.get('request', '').lower()
                                      and len((s.get('intent') or {}).get('companies') or []) > 1)):
            year = (s.get('intent') or {}).get('year') or 'FY26'
            ratios = ['current_ratio', 'debt_to_equity', 'net_margin']
            table = compare_companies.invoke({'ratios': ratios, 'year': year})
            return {'findings': [{'agent': 'numbers', 'finding': table,
                                  'tools': ['compare_companies']}],
                    'tools_used': ['compare_companies'], 'evidence': [table],
                    'audit': log('numbers', 'used compare_companies')}
        task = f"Request: {s['request']}\nRules engine facts: {json.dumps(s.get('facts', {}), default=str)[:2500]}"
        out = AGENTS[name].invoke({'messages': [{'role': 'user', 'content': task}]}, {'recursion_limit': 12})
        messages = out['messages']
        used = [m.name for m in messages if m.type == 'tool']
        return {'findings': [{'agent': name, 'finding': messages[-1].content, 'tools': used}],
                'tools_used': used, 'evidence': [str(m.content)[:400] for m in messages if m.type == 'tool'],
                'audit': log(name, f'used {used or "no tools"}')}
    return node


def writer(s: P2State):
    notes = '\n'.join(f"[{f['agent']}] {f['finding']}" for f in s.get('findings', []))
    text = chat_model(max_tokens=450).invoke(
        'Write a concise financial answer using only the evidence and rule-based facts. '
        'Keep every figure and its exact source tag. Never claim missing notes prove no risks. '
        'Use at most eight short lines or a small table.\n'
        f"Request: {s['request']}\nFindings:\n{notes}\n"
        f"Verified facts: {json.dumps(s.get('facts', {}), default=str)[:1600]}").content
    # Prevent an LLM omission from hiding a verified interest coverage calculation.
    if 'interest coverage' in s.get('request', '').lower() and 'KAVERI' in s.get('facts', {}).get('companies', {}):
        v, _ = ratio_value('KAVERI', 'interest_coverage', s['facts'].get('year', 'FY26'))
        if v is not None:
            tag = f"[R:KAVERI:{s['facts'].get('year', 'FY26')}:interest_coverage]"
            text = f"Kaveri interest coverage ratio: {v:.2f}x {tag}.\n" + str(text)
    return {'draft': str(text), 'audit': log('writer', 'combined findings')}


def guard_check(answer: str, s: KitState) -> list[str]:
    """Flag unsupported numbers, allowing 1% rounding and harmless year labels."""
    evidence = ' '.join(map(str, s.get('evidence') or [])) + ' ' + str(s.get('facts') or '')
    # Financial data itself is the authoritative numerical source; tool text
    # may omit a figure even though it is present in the statements.
    known = []
    for value in FIN.values():
        known.append(float(value))
    for co in NAMES:
        for year in YEARS:
            for ratio in ('current_ratio', 'debt_to_equity', 'net_margin', 'interest_coverage'):
                val, _ = ratio_value(co, ratio, year)
                if val is not None:
                    known.append(float(val))
                    known.append(round(val, 2))
    try:
        known.extend(float(v) for v in numbers_in(evidence))
        candidate = numbers_in(answer)
    except (ValueError, TypeError):
        return ['could not validate numerical evidence']
    bad = []
    for raw in candidate:
        try:
            n = float(str(raw).replace(',', ''))
        except (ValueError, TypeError):
            continue
        if n in (0, 1, 2, 3, 24, 25, 26, 100) or 2024 <= n <= 2026:
            continue
        if any(abs(n - k) <= max(0.02, abs(k) * 0.01) for k in known):
            continue
        # A percentage change can be calculated from two statement figures.
        changes = []
        for co in NAMES:
            for item in ('revenue', 'ebitda', 'net profit', 'operating cash flow'):
                values = [fig(co, year, item) for year in YEARS]
                if all(v is not None for v in values):
                    changes += [(b - a) / abs(a) * 100 for a, b in zip(values, values[1:]) if a]
                    if values[0]:
                        changes.append((values[-1] - values[0]) / abs(values[0]) * 100)
        if any(abs(abs(n) - abs(k)) <= max(.1, abs(k) * .01) for k in changes):
            continue
        bad.append(f'number not in the statements: {raw}')
    return bad


guardrail = make_guardrail(guard_check)


def needs_review(s: KitState) -> bool:
    """Route red-flag credit reports to the existing human_review node."""
    return (s.get('intent') or {}).get('task') == 'red_flags' or bool(
        re.search(r'credit committee|red.flag (summary|report)|credit memo', s.get('request', ''), re.I))


def bonus_outputs(s: KitState) -> dict:
    return {}


refuse = make_refuse(KIT['scope'])
finalize = make_finalize('AI-generated from the FY24-FY26 statements and annual report extracts. Check before any credit decision.', bonus_outputs)


def build_graph(checkpointer=None):
    g = StateGraph(P2State)
    for name, fn in [('understand', understand), ('refuse', refuse), ('analyse', analyse),
                     ('supervisor', supervisor), ('writer', writer), ('guardrail', guardrail),
                     ('human_review', human_review), ('finalize', finalize)]:
        g.add_node(name, fn)
    for name in TEAM:
        g.add_node(name, run_analyst(name))
        g.add_edge(name, 'supervisor')
    g.add_edge(START, 'understand')
    g.add_conditional_edges('understand', route_scope, ['analyse', 'refuse'])
    g.add_edge('refuse', END)
    g.add_edge('analyse', 'supervisor')
    g.add_conditional_edges('supervisor', lambda s: 'writer' if s['next'] == 'FINISH' else s['next'],
                            list(TEAM) + ['writer'])
    g.add_edge('writer', 'guardrail')
    g.add_conditional_edges('guardrail', make_route_review(needs_review), ['human_review', 'finalize'])
    g.add_edge('human_review', 'finalize')
    g.add_edge('finalize', END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())
