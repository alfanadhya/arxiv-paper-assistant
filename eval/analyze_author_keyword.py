"""Analyse a run of eval/run_author_keyword.py: the tables of eval_final/author_keyword_agent_protocol.md §4,
for All (expected_ids) and Best (best_ids) side by side. Reads only the run folder; no models, Qdrant or Ollama.

    python -X utf8 eval/analyze_author_keyword.py eval/runs/<run_id>
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS = ROOT / "eval_final" / "author_keyword_questions.json"
STAGES = ["qdrant", "reranked", "sent_to_llm", "llm_selected"]
LOST_AT = {"qdrant": "search (not in Qdrant hits)", "reranked": "reranker",
           "llm_selected": "LLM (sent, not shown)"}


def pct(a: int, b: int) -> str:
    return f"{a}/{b} ({100 * a / b:.0f}%)" if b else "0/0"


def best_score(rec: dict, pid: str, default_cutoff):
    """(best rerank score of pid over the searches, the cutoff of that search, its reranked rank), or Nones."""
    best = (None, None, None)
    for s in rec["searches"]:
        if pid in s["reranked_ids"]:
            i = s["reranked_ids"].index(pid)
            cutoff = s.get("cutoff") if s.get("cutoff") is not None else default_cutoff
            if best[0] is None or s["reranked_scores"][i] > best[0]:
                best = (s["reranked_scores"][i], cutoff, i + 1)
    return best


def not_sent_reason(score, cutoff) -> str:
    """Reranked but not sent to the LLM: below the cutoff, or above it but outside the N+2 candidate slots."""
    if score is None or cutoff is None:
        return "not sent (reason unknown)"
    return "cutoff (score below it)" if score < cutoff else "N+2 slots (above cutoff, ranked too low)"


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    run = Path(sys.argv[1])
    records = [json.loads(l) for l in (run / "records.jsonl").open(encoding="utf-8") if l.strip()]
    version = json.loads((run / "system_version.json").read_text(encoding="utf-8"))
    all_q = json.load(QUESTIONS.open(encoding="utf-8"))["questions"]
    by_id = {q["id"]: q for q in all_q}
    default_cutoff = version.get("rerank_cutoff")
    # N+2 candidate slots per agent search; runs before run_author_keyword v1 + max_papers did not record it
    slots = version.get("agent_candidates", "not recorded (default 5)")

    print(f"Run {run.name}  commit {version.get('git_commit', version.get('commit', '?'))}  "
          f"{len(records)} of {len(all_q)} questions run\n")

    ok = [r for r in records if not r["crashed"]]
    print("Route check: agent mode", sum(r.get("mode") == "agent" for r in ok), f"/{len(records)};",
          "crashed", len(records) - len(ok), "; with errors", sum(bool(r.get("errors")) for r in ok))
    for r in ok:
        q = by_id[r["question_id"]]
        authors = {a for s in r["searches"] for a in s["authors"]}
        surname = q["author"].split()[-1].lower()
        if not any(surname in a.lower() for a in authors):
            print(f"  {r['question_id']}: author filter {sorted(authors)} does not contain '{q['author']}'")

    print("\n4.1 Per question")
    print("| Question | All shown | Best shown | Other shown | Agent search (query; authors) | Time |")
    print("|---|---|---|---|---|---|")
    for r in records:
        if r["crashed"]:
            print(f"| {r['question_id']} | CRASH | | | {r['errors'][0][:60]} | {r['latency_s']} s |")
            continue
        searches = " / ".join(f"`{s['query']}`; {', '.join(s['authors']) or '-'}" for s in r["searches"])
        print(f"| {r['question_id']} | {len(r['shown_expected'])}/{len(r['expected_ids'])} | "
              f"{len(r['shown_best'])}/{len(r['best_ids'])} | {', '.join(r['shown_other']) or '-'} | "
              f"{searches} | {r['latency_s']:.0f} s |")

    print("\n4.2 Totals (questions run)")
    print("| Measure | All | Best |\n|---|---|---|")
    for name, f in [("Recall of shown papers", None), ("Questions with at least one hit", any),
                    ("Questions fully answered", all)]:
        cells = []
        for ids_key, shown_key in [("expected_ids", "shown_expected"), ("best_ids", "shown_best")]:
            if f is None:
                cells.append(pct(sum(len(r[shown_key]) for r in ok), sum(len(r[ids_key]) for r in ok)))
            else:
                n = sum(1 for r in ok if (len(r[shown_key]) > 0 if f is any else len(r[shown_key]) == len(r[ids_key])))
                cells.append(pct(n, len(ok)))
        print(f"| {name} | {cells[0]} | {cells[1]} |")
    shown_total = sum(len(r["stages"]["llm_selected"]) for r in ok)
    print(f"\nPrecision of shown papers: {pct(sum(len(r['shown_expected']) for r in ok), shown_total)}")

    print("\n4.3 How far the papers got")
    print("| Stage | All | Best |\n|---|---|---|")
    n_all = sum(len(r["expected_ids"]) for r in ok)
    n_best = sum(len(r["best_ids"]) for r in ok)
    for st in STAGES:
        a = sum(1 for r in ok for p in r["expected_ids"] if r["expected_rank"][p][st] is not None)
        b = sum(1 for r in ok for p in r["best_ids"] if r["expected_rank"][p][st] is not None)
        print(f"| {st} | {pct(a, n_all)} | {pct(b, n_best)} |")

    print("\n4.4 Missed papers")
    print("| Question | Paper | Best? | Lost at | Ranks (qdrant, reranked, sent) | Detail |\n|---|---|---|---|---|---|")
    for r in ok:
        for p in r["expected_ids"]:
            ranks = r["expected_rank"][p]
            if ranks["llm_selected"] is not None:
                continue
            lost = next(st for st in STAGES if ranks[st] is None)
            score, cutoff, rank_in_search = best_score(r, p, default_cutoff)
            label = not_sent_reason(score, cutoff) if lost == "sent_to_llm" else LOST_AT[lost]
            detail = (f"rerank score {score:.3f} (cutoff {cutoff}), rank {rank_in_search} in its search; "
                      f"N+2 = {slots}" if score is not None else "")
            print(f"| {r['question_id']} | {p} {r['titles'].get(p, '')[:45]} | {'yes' if p in r['best_ids'] else 'no'} | "
                  f"{label} | {ranks['qdrant']}, {ranks['reranked']}, {ranks['sent_to_llm']} | {detail} |")

    print("\n4.5 Other papers shown (classify each by hand: false positive or possible ground-truth gap)")
    for r in ok:
        for p in r["shown_other"]:
            print(f"  {r['question_id']}: {p}  {r['titles'].get(p, '')}")


if __name__ == "__main__":
    main()
