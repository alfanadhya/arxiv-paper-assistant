"""LLM + web search baseline: Claude Sonnet run as the Claude Code subagent `arxiv-web-searcher`
(.claude/agents/arxiv-web-searcher.md: tools WebSearch + WebFetch only, searches limited to arxiv.org, no access to
project files). Claude Code sends each message to a fresh subagent; this script only lists the messages and
records the answers, scored with the same rules as eval/run_llm_only.py.

    python -X utf8 eval/run_claude_agent.py messages --test 6                  # numbered messages (no targets shown)
    python -X utf8 eval/run_claude_agent.py record --test 6 --run-id <id> --index 0 --answer-file a.json \
        [--seconds 41.2]

Tests 8 (author + keyword) and 9 (wrong-year titles) work the same way: --test 8 / --test 9; their records are
keyed by question id. Comparison: eval/compare_baselines_new_tests.py.

Test 7 (input cleaning cases, eval/input_cleaning_evaluation/cases.csv):
    python -X utf8 eval/run_claude_agent.py cases                                # numbered queries
    python -X utf8 eval/run_claude_agent.py record7 --case 3 --answer-file a.json [--seconds 9.1]
  -> eval/input_cleaning_evaluation/results_claude_sonnet_web_<date>.csv, same columns as results_llm_only_*.csv.

Output: eval/runs/<YYYYMMDD-HHMM>_claude_sonnet_web_t<N>/records.jsonl (same fields as the pure-LLM runs, plus
`searches`). A message already in records.jsonl is skipped by `record`.

Not the Claude API: Claude Code's own system prompt is added, and temperature/seed/token cap cannot be set.
Search results change over time, so a rerun can differ.
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

EVAL = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL))
from run_llm_only import RUNS, TESTS, clean_id, git_commit, item_key, load_messages, parse_answer, target_ranks  # noqa: E402

AGENT_FILE = EVAL.parent / ".claude" / "agents" / "arxiv-web-searcher.md"


def cmd_messages(args):
    for n, item in enumerate(load_messages(args.test)):
        print(json.dumps({"index": n, "message": item["message_sent"]}, ensure_ascii=False))


def cmd_record(args):
    items = load_messages(args.test)
    item = items[args.index]
    out = RUNS / args.run_id
    out.mkdir(parents=True, exist_ok=True)
    version = out / "system_version.json"
    if not version.exists():
        version.write_text(json.dumps({
            "runner_version": "run_claude_agent v1", "retrieval": "web search (WebSearch, allowed_domains arxiv.org)",
            "how": "Claude Code subagent arxiv-web-searcher, one fresh subagent per message",
            "model": "claude-sonnet (Claude Code 'sonnet' alias)", "agent_definition": AGENT_FILE.read_text(encoding="utf-8"),
            "test": args.test, "test_label": TESTS[args.test][0], "rag_run": TESTS[args.test][1],
            "git_commit": git_commit(), "started": datetime.now().isoformat(timespec="seconds")},
            indent=2, ensure_ascii=False), encoding="utf-8")
    records = out / "records.jsonl"
    done = {item_key(json.loads(l)) for l in records.open(encoding="utf-8") if l.strip()} if records.exists() else set()
    if item_key(item) in done:
        print(f"[{args.index}] already recorded, skipped")
        return
    text = Path(args.answer_file).read_text(encoding="utf-8")
    result = {"llm_papers": [], "refused": False, "note": "", "searches": None, "errors": [], "raw_content": text,
              "latency_s": args.seconds}
    try:
        answer = parse_answer(text)
        result["llm_papers"] = [{"title": p.title.strip(), "arxiv_id": clean_id(p.arxiv_id),
                                 "arxiv_id_written": p.arxiv_id.strip(), "year": p.year,
                                 "first_author": p.first_author.strip()} for p in answer.papers[:5] if p.title.strip()]
        result["refused"], result["note"] = answer.refused, answer.note.strip()
        start, end = text.find("{"), text.rfind("}")
        result["searches"] = json.loads(text[start:end + 1]).get("searches")
    except Exception as exc:
        result["errors"].append(f"{type(exc).__name__}: {str(exc)[:300]}")
    record = {**item, **result, "run_id": args.run_id, "test": args.test,
              "target_rank": target_ranks(item, result["llm_papers"])}
    with records.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    r = record["target_rank"]
    print(f"[{args.index}] {item_key(item):<11} {len(result['llm_papers'])} paper(s); rank by id {r['by_id']}, "
          f"by title {r['by_title']}; searches {result['searches']}"
          + (f"; error: {result['errors'][0][:60]}" if result["errors"] else ""))


def load_cleaning():
    sys.path.insert(0, str(EVAL / "input_cleaning_evaluation"))
    from retrieval import CASES_FILE, first_rank, load_cases, recall_at_k   # noqa: E402
    from llm_only import FIELDS                                              # noqa: E402
    return load_cases(CASES_FILE), first_rank, recall_at_k, FIELDS


def cmd_cases(args):
    cases, *_ = load_cleaning()
    for c in cases:
        print(json.dumps({"case": c["case"], "query": c["query"]}, ensure_ascii=False))


def cmd_record7(args):
    import csv
    cases, first_rank, recall_at_k, fields = load_cleaning()
    c = next(c for c in cases if c["case"] == args.case)
    out = Path(args.out) if args.out else EVAL / "input_cleaning_evaluation" / f"results_claude_sonnet_web_{datetime.now():%Y%m%d}.csv"
    if out.exists():
        with out.open(encoding="utf-8", newline="") as f:
            if any(int(r["case"]) == c["case"] for r in csv.DictReader(f)):
                print(f"case {c['case']} already recorded, skipped")
                return
    text = Path(args.answer_file).read_text(encoding="utf-8")
    papers, refused, note, errors = [], False, "", []
    try:
        answer = parse_answer(text)
        papers = [{"title": p.title.strip(), "arxiv_id": clean_id(p.arxiv_id)} for p in answer.papers[:5] if p.title.strip()]
        refused, note = answer.refused, answer.note.strip()
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {str(exc)[:300]}")
    ids = [p["arxiv_id"] for p in papers]
    rel = c["relevant_ids"]
    row = {"split": c["split"], "case": c["case"], "goal": c["goal"], "query": c["query"],
           "relevant_ids": ";".join(rel), "final_rank": first_rank(ids, rel),
           "final_recall@3": recall_at_k(ids[:3], rel), "final_recall@5": recall_at_k(ids[:5], rel),
           "final_top5": ";".join(ids[:5]), "llm_titles": " | ".join(p["title"] for p in papers),
           "refused": refused, "note": note, "errors": " ".join(errors), "done_reason": "agent", "time_s": args.seconds}
    new_file = not out.exists()
    with out.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if new_file:
            writer.writeheader()
        writer.writerow(row)
    print(f"case {c['case']:>2} {c['goal']:<22} rank={row['final_rank']} refused={refused} {len(ids)} paper(s)"
          + (f" error: {errors[0][:50]}" if errors else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("messages")
    m.add_argument("--test", type=int, required=True, choices=list(TESTS))
    r = sub.add_parser("record")
    r.add_argument("--test", type=int, required=True, choices=list(TESTS))
    r.add_argument("--run-id", required=True)
    r.add_argument("--index", type=int, required=True)
    r.add_argument("--answer-file", required=True)
    r.add_argument("--seconds", type=float)
    sub.add_parser("cases")
    r7 = sub.add_parser("record7")
    r7.add_argument("--case", type=int, required=True)
    r7.add_argument("--answer-file", required=True)
    r7.add_argument("--seconds", type=float)
    r7.add_argument("--out")
    args = ap.parse_args()
    {"messages": cmd_messages, "record": cmd_record, "cases": cmd_cases, "record7": cmd_record7}[args.cmd](args)


if __name__ == "__main__":
    main()
