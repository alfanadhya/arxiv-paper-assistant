"""Send the author + keyword questions of eval_final/author_keyword_questions.json to the app as plain messages
(no search= / title= key, so the app takes the agent route) and score what it shows against expected_ids and
best_ids. Protocol: eval_final/author_keyword_agent_protocol.md.

Run from the project folder (Qdrant and Ollama must be up):
    python -X utf8 eval/run_author_keyword.py                  # all questions
    python -X utf8 eval/run_author_keyword.py q3a q2b q6a      # only these question ids
    python -X utf8 eval/run_author_keyword.py --questions eval_final/wrong_year_title_questions.json --name wrong_year_agent

Output, in a new folder eval/runs/<YYYYMMDD-HHMM>_author_keyword_agent/:
    records.jsonl         one line per question, written as soon as it is done
    system_version.json   git commit, models, collection, settings
    run_log.txt           console output

A record holds everything run_ground_truth.run_paper records (mode, searches, stages, answer, errors, ...) plus:
    question_id, expected_ids, best_ids
    expected_rank     arXiv id -> 1-based rank in each stage (qdrant, reranked, sent_to_llm, llm_selected); null = absent
    shown_expected    expected_ids the app showed
    shown_best        best_ids the app showed
    shown_other       papers the app showed that are not in expected_ids
The inherited target_id / target_rank fields refer to best_ids[0] only; use expected_rank instead.
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

EVAL = Path(__file__).resolve().parent
ROOT = EVAL.parent
sys.path.insert(0, str(EVAL))
from run_eval import RUNS, Tee, norm_id, system_version   # noqa: E402
from run_ground_truth import run_paper                    # noqa: E402

QUESTIONS = ROOT / "eval_final" / "author_keyword_questions.json"


def score(record: dict, q: dict) -> dict:
    stages = record["stages"]
    shown = stages["llm_selected"]
    return {"expected_rank": {pid: {s: (ids.index(pid) + 1 if pid in ids else None) for s, ids in stages.items()}
                              for pid in q["expected_ids"]},
            "shown_expected": [p for p in q["expected_ids"] if p in shown],
            "shown_best": [p for p in q["best_ids"] if p in shown],
            "shown_other": [p for p in shown if p not in q["expected_ids"]]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="*", help="question ids to run, e.g. q3a q2b (default: all)")
    ap.add_argument("--tag", help="suffix for the run folder name, e.g. --tag qdrant_server_all12")
    ap.add_argument("--questions", type=Path, default=QUESTIONS,
                    help="questions file in the same format (default: eval_final/author_keyword_questions.json)")
    ap.add_argument("--name", default="author_keyword_agent", help="run folder name after the timestamp")
    args = ap.parse_args()
    questions_file = args.questions.resolve()

    questions = json.load(questions_file.open(encoding="utf-8"))["questions"]
    if args.ids:
        unknown = set(args.ids) - {q["id"] for q in questions}
        if unknown:
            raise SystemExit(f"Unknown question ids: {sorted(unknown)}")
        questions = [q for q in questions if q["id"] in args.ids]

    run_id = f"{datetime.now():%Y%m%d-%H%M}_{args.name}" + (f"_{args.tag}" if args.tag else "")
    out = RUNS / run_id
    out.mkdir(parents=True, exist_ok=False)
    sys.stdout = Tee(out / "run_log.txt")

    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    print(f"Run {run_id}: {len(questions)} question(s), no mode key (agent route)")
    import threeofus_main as app

    app.warmup(print)
    retriever = app.get_retriever()
    qdrant_log: list = []
    original_retrieve = retriever.retrieve

    def logged_retrieve(query, k, metadata, sparse_query=None):   # keep every raw Qdrant list
        hits = original_retrieve(query, k, metadata, sparse_query=sparse_query)
        qdrant_log.append({"query": query, "sparse_query": sparse_query, "k": k, "filters": repr(metadata),
                           "hits": [{"arxiv_id": norm_id(h.arxiv_id), "title": h.title} for h in hits]})
        return hits

    retriever.retrieve = logged_retrieve
    version = dict(system_version(app, retriever, "author_keyword", "none"), runner_version="run_author_keyword v1",
                   rerank_cutoff=app.RERANK_CUTOFF, max_papers=app.MAX_PAPERS,
                   agent_candidates=app.AGENT_CANDIDATES,   # N+2: papers one agent search can send to the LLM
                   ground_truth_file=str(questions_file.relative_to(ROOT)))
    (out / "system_version.json").write_text(json.dumps(version, indent=2, ensure_ascii=False), encoding="utf-8")

    for i, q in enumerate(questions, start=1):
        record = run_paper(app, {"arxiv_id": q["best_ids"][0], "title": ""}, q["query"], qdrant_log)
        record.update(run_id=run_id, question_id=q["id"], expected_ids=q["expected_ids"], best_ids=q["best_ids"])
        if not record["crashed"]:
            record.update(score(record, q))
        with (out / "records.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        print(f"\n[{i}/{len(questions)}] {q['id']}  {record['latency_s']}s  mode={record.get('mode')}  query: {q['query']}")
        if record["crashed"]:
            print("  CRASH", record["errors"][0])
            continue
        for s in record["searches"]:
            print(f"  search: query={s['query']!r} authors={s['authors']} years={s['year_from']}-{s['year_to']} "
                  f"qdrant={len(s['qdrant_ids'])} sent_to_llm={len(s['sent_to_llm_ids'])}")
        print(f"  shown: {record['stages']['llm_selected']}")
        print(f"  expected shown {len(record['shown_expected'])}/{len(q['expected_ids'])}, "
              f"best shown {len(record['shown_best'])}/{len(q['best_ids'])}, other shown {record['shown_other']}")
        for pid, ranks in record["expected_rank"].items():
            print(f"    {pid}: {ranks}")
        if record["errors"] or record["warnings"]:
            print("  errors:", record["errors"], "warnings:", record["warnings"])

    print(f"\nRecords: {out / 'records.jsonl'}")


if __name__ == "__main__":
    main()
