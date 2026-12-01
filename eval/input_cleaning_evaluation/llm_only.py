"""Pure-LLM baseline for the input cleaning cases (cases.csv): each query is sent, exactly as written, to the
same model the RAG run used (qwen3:4b on Ollama) with NO retrieval and NO input checks. The prompt, settings and
answer schema are those of eval/run_llm_only.py.

Compared with results_20261119.csv (the RAG run on the same cases):
    relevance cases (relevant_id filled)   is a relevant paper among the model's papers (by arXiv id)?
    rejected-input cases (RAG: errors)     does the model still answer, or say something is wrong (refused/note)?
    out_of_domain                          does the model refuse, as the RAG app does?

Run from the project folder (only Ollama must be up):
    python -X utf8 eval/input_cleaning_evaluation/llm_only.py --split dev
    python -X utf8 eval/input_cleaning_evaluation/llm_only.py               # all 55 cases

Output: results_llm_only_<date>.csv in this folder, one row per case, written as each case finishes.
Rerun with --out <same file> to continue: cases already in it are skipped.
"""

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))   # eval/: run_llm_only
from run_llm_only import ask_llm, load_app, make_llm, settings   # noqa: E402
sys.path.insert(0, str(HERE))
from retrieval import CASES_FILE, first_rank, load_cases, recall_at_k   # noqa: E402

FIELDS = ["split", "case", "goal", "query", "relevant_ids", "final_rank", "final_recall@3", "final_recall@5",
          "final_top5", "llm_titles", "refused", "note", "errors", "done_reason", "time_s"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["dev", "test"], help="only this split (default: all)")
    ap.add_argument("--out", help="CSV to write or continue (default: results_llm_only_<date>.csv)")
    args = ap.parse_args()

    cases = load_cases(CASES_FILE)
    if args.split:
        cases = [c for c in cases if c["split"] == args.split]
    out = Path(args.out) if args.out else HERE / f"results_llm_only_{datetime.now():%Y%m%d}.csv"
    done = set()
    if out.exists():
        with out.open(encoding="utf-8", newline="") as f:
            done = {int(r["case"]) for r in csv.DictReader(f)}
    todo = [c for c in cases if c["case"] not in done]

    app = load_app()
    llm = make_llm(app)
    version = out.with_suffix(".settings.json")
    if not version.exists():
        version.write_text(json.dumps(dict(settings(app), cases_file=str(CASES_FILE.name),
                                           compared_with="results_20261119.csv"), indent=2, ensure_ascii=False),
                           encoding="utf-8")
    print(f"Model: {app.LLM_LABEL}, no retrieval. {len(done)} cases done, {len(todo)} to run. Output: {out}")

    new_file = not out.exists()
    for c in todo:
        result = ask_llm(llm, c["query"])
        ids = [p["arxiv_id"] for p in result["llm_papers"]]
        rel = c["relevant_ids"]
        row = {"split": c["split"], "case": c["case"], "goal": c["goal"], "query": c["query"],
               "relevant_ids": ";".join(rel), "final_rank": first_rank(ids, rel),
               "final_recall@3": recall_at_k(ids[:3], rel), "final_recall@5": recall_at_k(ids[:5], rel),
               "final_top5": ";".join(ids[:5]), "llm_titles": " | ".join(p["title"] for p in result["llm_papers"]),
               "refused": result["refused"], "note": result["note"], "errors": " ".join(result["errors"]),
               "done_reason": result["done_reason"], "time_s": result["latency_s"]}
        with out.open("a", encoding="utf-8", newline="") as f:   # one row at a time: readable while running
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            if new_file:
                writer.writeheader()
                new_file = False
            writer.writerow(row)
        print(f"case {c['case']:>2} {c['goal']:<22} rank={row['final_rank']} refused={row['refused']} "
              f"{len(ids)} paper(s) {row['time_s']:.1f}s" + (f" error: {row['errors'][:50]}" if row["errors"] else ""))
    print("Done. Results saved to", out)


if __name__ == "__main__":
    main()
