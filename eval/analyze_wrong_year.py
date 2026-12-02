"""Analyse a run of eval/run_author_keyword.py on eval_final/wrong_year_title_questions.json.
Reads only the run folder and the questions file; no models, Qdrant or Ollama.

    python -X utf8 eval/analyze_wrong_year.py eval/runs/<run_id>
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS = ROOT / "eval_final" / "wrong_year_title_questions.json"
VARIANTS = ["correct", "no_year", "plus1", "minus1"]
STAGES = ["qdrant", "reranked", "sent_to_llm", "llm_selected"]


def year_filter(rec: dict) -> str:
    """Year filters of the agent's searches, e.g. '2014-2014' or '-' when none was set."""
    f = [f"{s['year_from'] or ''}-{s['year_to'] or ''}" for s in rec["searches"]
         if s.get("year_from") or s.get("year_to")]
    return ", ".join(f) if f else "-"


def filter_excludes(rec: dict, year: int) -> bool:
    """True if every search had a year filter that leaves out the paper's true year."""
    if not rec["searches"]:
        return False
    return all((s.get("year_from") and year < s["year_from"]) or (s.get("year_to") and year > s["year_to"])
               for s in rec["searches"])


def lost_at(rec: dict, pid: str) -> str:
    ranks = rec["expected_rank"][pid]
    if ranks["llm_selected"] is not None:
        return "shown"
    st = next(s for s in STAGES if ranks[s] is None)
    if st == "sent_to_llm":
        for s in rec["searches"]:
            if pid in s["reranked_ids"]:
                sc = s["reranked_scores"][s["reranked_ids"].index(pid)]
                cut = s.get("cutoff") or rec.get("_cutoff")
                return f"cutoff ({sc:.2f})" if cut is not None and sc < cut else f"N+2 slots ({sc:.2f})"
    return {"qdrant": "search", "reranked": "reranker", "llm_selected": "LLM"}[st]


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    run = Path(sys.argv[1])
    recs = [json.loads(l) for l in (run / "records.jsonl").open(encoding="utf-8") if l.strip()]
    version = json.loads((run / "system_version.json").read_text(encoding="utf-8"))
    qs = {q["id"]: q for q in json.load(QUESTIONS.open(encoding="utf-8"))["questions"]}
    by = {}
    for r in recs:
        r["_cutoff"] = version.get("rerank_cutoff")
        by[r["question_id"]] = r
    print(f"Run {run.name}  commit {version.get('git_commit', '?')}  {len(recs)} of {len(qs)} questions run")
    crashed = [r["question_id"] for r in recs if r["crashed"]]
    print("Crashed:", crashed or "none", "| agent mode:", sum(r.get("mode") == "agent" for r in recs), f"/{len(recs)}")

    def found(r):
        return bool(r and not r["crashed"] and r["shown_expected"])

    print("\n1. Found per variant (out of 10 papers)")
    print("| Variant | Found | Year filter set | Filter excludes true year | Other paper shown | Nothing shown |")
    print("|---|---|---|---|---|---|")
    run_variants = [v for v in VARIANTS if any(qs[i]["variant"] == v for i in by)]   # skip variants not run
    for v in run_variants:
        rs = [by.get(i) for i, q in qs.items() if q["variant"] == v]
        ok = [r for r in rs if r and not r["crashed"]]
        print(f"| {v} | {sum(found(r) for r in rs)}/10 | {sum(year_filter(r) != '-' for r in ok)} | "
              f"{sum(filter_excludes(r, qs[r['question_id']]['true_year']) for r in ok)} | "
              f"{sum(bool(r['shown_other']) for r in ok)} | {sum(not r['stages']['llm_selected'] for r in ok)} |")

    print("\n2. Per paper (Y = shown; otherwise where it was lost)")
    print("| Group | Title type | " + " | ".join(VARIANTS) + " |")
    print("|---|---|" + "---|" * len(VARIANTS))
    for g in sorted({q["paper_group"] for q in qs.values()}):
        cells, ttype = [], None
        for v in VARIANTS:
            q = qs[f"{g}_{v}"]
            ttype = q["title_type"]
            r = by.get(q["id"])
            if r is None:
                cells.append("not run")
            elif r["crashed"]:
                cells.append("CRASH")
            else:
                st = lost_at(r, q["expected_ids"][0])
                cells.append("Y" if st == "shown" else st)
        print(f"| {g} | {ttype} | " + " | ".join(cells) + " |")

    print("\n3. Found by title type")
    for t in ["specific", "medium", "generic"]:
        row = []
        for v in run_variants:
            ids = [i for i, q in qs.items() if q["title_type"] == t and q["variant"] == v]
            row.append(f"{v} {sum(found(by.get(i)) for i in ids)}/{len(ids)}")
        print(f"  {t}: " + ", ".join(row))

    print("\n4. Drop from control: found with the correct year, missed with a wrong year")
    for g in sorted({q["paper_group"] for q in qs.values()}):
        if found(by.get(f"{g}_correct")):
            miss = [v for v in ["plus1", "minus1"] if by.get(f"{g}_{v}") and not found(by[f"{g}_{v}"])]
            if miss:
                print(f"  {g}: missed in {', '.join(miss)}")

    print("\n5. Details per question (year filter the agent set; other papers shown)")
    print("| Question | Given year | Agent year filter | Shown expected | Other shown | Mentions true year |")
    print("|---|---|---|---|---|---|")
    for i, q in qs.items():
        r = by.get(i)
        if not r or r["crashed"]:
            continue
        mention = str(q["true_year"]) in (r.get("answer") or "") if q["variant"] in ("plus1", "minus1") else ""
        others = "; ".join(f"{p} {r['titles'].get(p, '')[:40]}" for p in r["shown_other"]) or "-"
        print(f"| {i} | {q['given_year'] or '-'} | {year_filter(r)} | {'yes' if r['shown_expected'] else 'no'} | "
              f"{others} | {mention} |")


if __name__ == "__main__":
    main()
