"""
DAY 3 · LEVEL 7 · CAPSTONE checker

  python day3/labs/lab7_capstone.py --kit p2            first time: pick your kit (p1, p2, p3, p9 or your own folder)
  python day3/labs/lab7_capstone.py                     after that it remembers your kit
  python day3/labs/lab7_capstone.py --stretch           extra challenge: everything + the bonus + full CAPSTONE.md
  python day3/labs/lab7_capstone.py --only T3           run one test while you work on a TODO (fast)

What it does
  1. Loads YOUR agent (day3/capstone/<kit>/agent.py) and draws its graph → <kit>/graph.mmd
  2. Runs the golden tests in <kit>/tests.json (approvals are answered automatically)
  3. Runs the guardrail unit tests
  4. Checks your CAPSTONE.md (the document EY scores)
  5. Writes <kit>/eval_report.md — paste it into your presentation
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CAP = ROOT / "day3" / "capstone"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(CAP))
from harness import (DOC_SECTIONS, KITS, doc_status, guard_case, kit_dir, list_kits, load_kit,  # noqa: E402
                     load_tests, run_case, score_case, structure, write_diagram)
from _shared.llm import METER, usd_cost                                  # noqa: E402
from _shared.progress import save_result                                 # noqa: E402

CHOICE = CAP / "my_kit.txt"


def pick_kit(arg):
    if arg:
        name = kit_dir(arg).name
        CHOICE.write_text(name)
        return name
    if CHOICE.exists():
        return CHOICE.read_text().strip()
    print("\nWhich capstone kit are you building?")
    for k, v in KITS.items():
        print(f"   {k}  →  {v}")
    if not sys.stdin.isatty():
        sys.exit("Run again with --kit p2 (or p1, p3, p9).")
    name = kit_dir(input("Type p1, p2, p3 or p9 and press Enter: ").strip().lower()).name
    CHOICE.write_text(name)
    return name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit")
    ap.add_argument("--stretch", action="store_true")
    ap.add_argument("--only")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    name = pick_kit(a.kit)
    mod, d = load_kit(name)
    graph = mod.build_graph()
    st = structure(graph, mod)
    mm = write_diagram(graph, d)
    print(f"\n=== CAPSTONE #{getattr(mod, 'KIT', {}).get('no', '?')} · {getattr(mod, 'KIT', {}).get('title', name)} ===")
    print(f"   graph: {len(st['nodes'])} nodes {st['nodes']} · {st['conditional_edges']} conditional edges · tools {st['tools']}")
    if mm:
        print(f"   diagram saved: {mm.relative_to(ROOT)}  (paste into https://mermaid.live or the CAPSTONE.md)")

    tests = load_tests(d)
    if a.only:
        tests = [t for t in tests if t["id"].lower() == a.only.lower()]
    rows = []
    for t in tests:
        if t.get("bonus") and not a.stretch and not a.only:
            continue
        if t.get("type") == "guard":
            ok, probs, flags = guard_case(mod, t)
            print(f"\n   {'✅' if ok else '❌'} {t['id']} guardrail unit test · flags {flags or 'none'}" + (f" · {probs}" if probs else ""))
            rows.append({"id": t["id"], "kind": "guard", "ok": ok, "problems": probs, "bonus": False, "ms": 0, "review": False, "todo": t.get("todo")})
            continue
        print(f"\n   ▶ {t['id']}{' (BONUS)' if t.get('bonus') else ''}: {t['input']}")
        try:
            final, pauses, ms = run_case(graph, t, show=not a.quiet)
            ok, probs = score_case(t, final, pauses)
        except Exception as e:
            final, pauses, ms, ok, probs = {}, [], 0, False, [f"crashed: {type(e).__name__}: {str(e)[:160]}"]
        ans = " ".join((final.get("answer") or "").split())
        print(f"     answer → {ans[:330]}{'…' if len(ans) > 330 else ''}")
        print(f"   {'✅' if ok else '❌'} {t['id']}  route {final.get('route', '?')} · tools {final.get('tools_used') or '-'} · {ms} ms"
              + (f"\n      problems: {'; '.join(probs)}" if probs else ""))
        rows.append({"id": t["id"], "kind": "flow", "ok": ok, "problems": probs, "bonus": bool(t.get("bonus")), "ms": ms,
                     "review": bool(pauses), "refused": final.get("route") == "refused",
                     "audit": len(final.get("audit") or []), "input": t["input"], "todo": t.get("todo"),
                     "must_refuse": bool(t.get("expect", {}).get("refused"))})

    if a.only:
        print("\n   (--only run: no code. Run without --only to get your code.)")
        return

    core = [r for r in rows if not r["bonus"]]
    passed = sum(r["ok"] for r in core)
    doc = doc_status(d)
    filled = sum(w >= 25 for w in doc.values())
    flows = [r for r in core if r["kind"] == "flow"]
    print("\n   CAPSTONE.md sections (25+ words each, the > hint lines do not count):")
    for s, w in doc.items():
        print(f"     {'✅' if w >= 25 else '⬜'} {s} ({w} words)")
    todo_left = sorted({r["todo"] for r in rows if r.get("todo") and not r["ok"]})
    if todo_left:
        print(f"\n   👉 Failing tests point to TODO {', '.join(map(str, todo_left))} in agent.py (prompts: day3/capstone/PROMPTS.md)")

    checks = {
        f"Golden tests passed ({passed}/{len(core)}, need 80%)": passed >= 0.8 * len(core),
        "Approval gate paused a run and resumed it": any(r["review"] and r["ok"] for r in flows),
        "Guardrail catches the bad answer (guard tests)": all(r["ok"] for r in core if r["kind"] == "guard"),
        "Out-of-scope / injection requests refused": all(r["ok"] for r in flows if r.get("must_refuse")),
        "Graph has 5+ nodes, a conditional edge and 2+ tools": len(st["nodes"]) >= 5 and st["conditional_edges"] >= 1 and len(st["tools"]) >= 2,
        f"CAPSTONE.md: {filled}/8 sections written (need 4)": filled >= 4,
    }
    bonus = [r for r in rows if r["bonus"]]
    if a.stretch:
        checks = {f"All golden tests pass ({passed}/{len(core)})": passed == len(core),
                  f"Bonus feature works ({sum(r['ok'] for r in bonus)}/{len(bonus)})": bool(bonus) and all(r["ok"] for r in bonus),
                  f"CAPSTONE.md complete ({filled}/8 sections)": filled == 8}

    # the evaluation report for the presentation
    rep = [f"# Evaluation report — Capstone #{mod.KIT.get('no', '?')} {mod.KIT.get('title', '')}",
           f"Run {datetime.now():%d %b %Y %H:%M} · model calls {METER['calls']} · tokens {METER['prompt_tokens'] + METER['completion_tokens']} · ≈ {usd_cost():.4f} USD", "",
           f"**Golden tests: {passed}/{len(core)} passed**" + (f" · bonus {sum(r['ok'] for r in bonus)}/{len(bonus)}" if bonus else ""), "",
           "| Test | Type | Result | Needed approval | Time (ms) | Problems |", "|---|---|---|---|---|---|"] + \
          [f"| {r['id']} | {r['kind']}{' (bonus)' if r['bonus'] else ''} | {'✅' if r['ok'] else '❌'} | {'yes' if r['review'] else 'no'} | {r['ms']} | {'; '.join(r['problems']) or '-'} |" for r in rows] + \
          ["", f"Graph: {len(st['nodes'])} nodes ({', '.join(st['nodes'])}), {st['conditional_edges']} conditional edges. Tools: {', '.join(st['tools'])}.",
           "Diagram: graph.mmd (Mermaid).", "", "Limitations seen in this run: (write 2-3 lines here before you present)"]
    (d / "eval_report.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print(f"\n   📄 evaluation report: {(d / 'eval_report.md').relative_to(ROOT)}")
    details = {"kit": name, "passed": passed, "total": len(core), "doc_sections": filled, "score": f"{passed}/{len(core)}"}
    ok = all(checks.values())
    save_result(3, "L7", f"Capstone {name}", ok and not a.stretch, ok and a.stretch, checks, details)


if __name__ == "__main__":
    main()
