"""Pure-LLM baseline: send the ground-truth messages to the same model the RAG runs used (qwen3:4b on Ollama),
with NO retrieval (no Qdrant, no reranker, no tools), and record which papers the model names from memory.

The question it answers: does the RAG system find the right paper more often than the same LLM alone?

Every message is taken word for word from the RAG run it is compared with (its records.jsonl, field
message_sent), so both systems got exactly the same input:

    --test 1   titles, no keyword            vs eval/runs/20261117_ground_truth_title_withoutkey
    --test 2   rewritten query instruction    vs eval/runs/20261121_ground_truth_title_rewritten_newprompt_v2 (11)
    --test 3   search= <title>               vs eval/runs/20261121_ground_truth_title_search_key
    --test 4   title= <title>                vs eval/runs/20261117_ground_truth_title_key
    --test 5   title + year= / author=       vs eval/runs/20261119_ground_truth_title_with_filter
    --test 6   abstract-based question       vs eval/runs/20261117_ground_truth_question
    --test 8   author + keyword (12)          vs eval/runs/20261202-1050_author_keyword_agent_qdrant_server_all12
    --test 9   wrong-year titles (40)         vs eval/runs/20261202-1509_wrong_year_agent_pm1
Tests 8 and 9 read their messages from eval_final/*_questions.json (the same text the RAG run sent) and record
one line per question, with target_rank.expected = {arXiv id: {by_id, by_title}} for every correct paper.

The model settings are the RAG agent's: reasoning on, temperature AGENT_TEMPERATURE, seed AGENT_SEED, the app's
num_ctx; the output cap is NUM_PREDICT (8,192, twice the agent's, see there). Its answer is held to a JSON schema
(up to 5 papers, best first).

Run from the project folder (only Ollama must be up):
    python -X utf8 eval/run_llm_only.py --test 6 --limit 2
    python -X utf8 eval/run_llm_only.py --test all          # tests 1-6, one run folder each

Output, in eval/runs/<date>_llm_only_t<N>/:
    records.jsonl         one line per paper, written as soon as that paper is done
    system_version.json   model, settings, prompt, git commit, the RAG run it is compared with
    run_log.txt           console output
If a run stops, rerun with --run-id <same id>: papers already in records.jsonl are skipped.

One record:
    target_id, target_title, target_year, message_sent
    llm_papers            [{title, arxiv_id, year, first_author}] as the model wrote them, best first
                          (arxiv_id reduced to the bare id, e.g. 'arXiv:1706.03762v5' -> '1706.03762')
    refused, note         the model said the request is not about papers / something is wrong with it
    target_rank           1-based rank of the target, null = absent:
                            by_id           the arXiv id the model wrote is the target's
                            by_title        the title matches (lowercase, punctuation removed, difflib ratio >= 0.9)
                            by_author_year  right first-author last name and year, whatever title/id was written
    reasoning, done_reason, errors, latency_s
"""

import argparse
import json
import re
import subprocess
import sys
import time
import traceback
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path

from pydantic import BaseModel, Field

EVAL = Path(__file__).resolve().parent
ROOT = EVAL.parent
sys.path.insert(0, str(EVAL))
from run_eval import RUNS, Tee, norm_id   # noqa: E402

GROUND_TRUTH = EVAL / "data" / "ground_truth.jsonl"
RUNNER_VERSION = "run_llm_only v1"

# test number -> (label, the RAG run whose messages are reused and which it is compared with)
TESTS = {
    1: ("Titles, no keyword", "20261117_ground_truth_title_withoutkey"),
    2: ("Titles, rewritten query instruction (11 titles)", "20261121_ground_truth_title_rewritten_newprompt_v2"),
    3: ("Titles, search= route", "20261121_ground_truth_title_search_key"),
    4: ("Titles, title= route", "20261117_ground_truth_title_key"),
    5: ("Titles plus one filter", "20261119_ground_truth_title_with_filter"),
    6: ("Abstract-based questions", "20261117_ground_truth_question"),
    8: ("Author + keyword questions", "20261202-1050_author_keyword_agent_qdrant_server_all12"),
    9: ("Wrong-year titles", "20261202-1509_wrong_year_agent_pm1"),
}

# Tests 8 and 9 come from a questions file (eval_final/), one record per question: a question can have several
# correct papers (expected_ids / best_ids), and in test 9 the same paper is asked four times.
QUESTION_FILES = {
    8: ROOT / "eval_final" / "author_keyword_questions.json",
    9: ROOT / "eval_final" / "wrong_year_title_questions.json",
}

SYSTEM_PROMPT = """You are a research assistant that helps people find arXiv papers.
You have NO search tool and no database: answer only from what you know.

For the user's message, list up to 5 arXiv papers that best match it, best match first. For each paper give:
- title: the exact paper title
- arxiv_id: its arXiv identifier, e.g. 1706.03762 (empty string if you do not know it)
- year: the year it appeared on arXiv (null if unknown)
- first_author: the first author's full name (empty string if unknown)

Put every paper you mean in "papers", even when the message names it exactly: a paper mentioned only in "note"
does not count. Only list papers you believe really exist. If you do not know any matching paper, return an
empty list.
If the message is not a request about research papers, or cannot be understood, set refused to true and return
an empty list. "note" is at most one short sentence: why you refused, or a problem with the message; otherwise
an empty string.

Answer with JSON only, in this order: {"papers": [...], "refused": false, "note": ""}"""

# --scope cs: the same prompt limited to computer science, the scope of the RAG corpus (CS-related arXiv papers).
CS_PROMPT = (SYSTEM_PROMPT.replace("helps people find arXiv papers", "helps people find arXiv computer science papers")
             .replace("list up to 5 arXiv papers", "list up to 5 arXiv computer science papers"))
assert CS_PROMPT.count("computer science") == 2

ARXIV_NEW_RE = re.compile(r"(\d{4}\.\d{4,5})")
ARXIV_OLD_RE = re.compile(r"([a-z\-]+(?:\.[A-Z]{2})?/\d{7})", re.I)


# Every field is required (no defaults), so Ollama's schema-constrained output must write them, papers first.
# Without this the model often wrote its answer into a long `note` and left `papers` empty.
class LLMPaper(BaseModel):
    title: str
    arxiv_id: str
    year: int | None
    first_author: str


class LLMAnswer(BaseModel):
    papers: list[LLMPaper] = Field(max_length=5)
    refused: bool
    note: str = Field(max_length=200)


def clean_id(raw: str) -> str:
    """'arXiv:1706.03762v5' / 'https://arxiv.org/abs/1706.03762' -> '1706.03762'; '' if no id in it."""
    raw = str(raw or "")
    m = ARXIV_NEW_RE.search(raw) or ARXIV_OLD_RE.search(raw)
    return norm_id(m.group(1)) if m else ""


def norm_title(title: str) -> str:
    return " ".join(re.sub(r"[^0-9a-z]+", " ", str(title or "").lower()).split())


def same_title(a: str, b: str, threshold: float = 0.9) -> bool:
    a, b = norm_title(a), norm_title(b)
    return bool(a and b) and (a == b or SequenceMatcher(None, a, b).ratio() >= threshold)


def rank_by_id(target_id: str, papers: list[dict]) -> int | None:
    return next((n for n, p in enumerate(papers, start=1) if p["arxiv_id"] == target_id), None)


def rank_by_title(target_title: str, papers: list[dict]) -> int | None:
    return next((n for n, p in enumerate(papers, start=1) if same_title(p["title"], target_title)), None)


def rank_by_author_year(lastnames: list[str], year: int | None, papers: list[dict]) -> int | None:
    """The model named the right first author (last name) and year, whatever title or id it wrote."""
    names = {n.lower() for n in lastnames or []}
    for n, p in enumerate(papers, start=1):
        words = re.findall(r"[^\W\d_]+", p.get("first_author") or "", re.UNICODE)
        if year and p.get("year") == year and words and words[-1].lower() in names:
            return n
    return None


def target_ranks(item: dict, papers: list[dict]) -> dict:
    ranks = {"by_id": rank_by_id(item["target_id"], papers),
             "by_title": rank_by_title(item["target_title"], papers),
             "by_author_year": rank_by_author_year(item.get("target_lastnames", []), item.get("target_year"), papers)}
    if "expected_ids" in item:   # tests 8 and 9: every correct paper, matched by id and by title
        titles = item["expected_titles"]
        ranks["expected"] = {pid: {"by_id": rank_by_id(pid, papers), "by_title": rank_by_title(titles[pid], papers)}
                             for pid in item["expected_ids"]}
    return ranks


def item_key(item: dict) -> str:
    """What marks a message as done: the question id for tests 8-9 (a paper can be asked more than once)."""
    return item.get("question_id") or item["target_id"]


# Output cap: twice the agent's (AGENT_MAX_TOKENS, 4,096 on Ollama). With 4,096 the model spent the whole budget
# thinking about some famous titles and never wrote an answer. A bigger cap only helps the pure LLM.
NUM_PREDICT = 8192


def make_llm(app):
    """The RAG agent's model and settings, with the answer held to the LLMAnswer JSON schema."""
    return app.chat_llm(reasoning=True, temperature=app.AGENT_TEMPERATURE, seed=app.AGENT_SEED,
                        num_predict=NUM_PREDICT, format=LLMAnswer.model_json_schema())


def parse_answer(text: str) -> LLMAnswer:
    """Read the JSON leniently: the schema guides the model, but a too-long note or a missing field must not
    throw away the papers it did write."""
    try:
        data = json.loads(text)
    except Exception:
        start, end = text.find("{"), text.rfind("}")   # JSON wrapped in other text
        if start < 0 or end <= start:
            raise
        data = json.loads(text[start:end + 1])
    papers = []
    for p in (data.get("papers") or [])[:5]:
        if isinstance(p, dict):
            year = p.get("year")
            papers.append(LLMPaper(title=str(p.get("title") or ""), arxiv_id=str(p.get("arxiv_id") or ""),
                                   year=int(year) if str(year or "").strip().isdigit() else None,
                                   first_author=str(p.get("first_author") or "")))
    return LLMAnswer.model_construct(papers=papers, refused=bool(data.get("refused")),
                                     note=str(data.get("note") or "")[:500])


def ask_llm(llm, message: str, system: str = SYSTEM_PROMPT) -> dict:
    """One message, no history. Returns papers, refused, note, reasoning, done_reason, errors, latency_s."""
    from langchain_core.messages import HumanMessage, SystemMessage
    started = time.perf_counter()
    out = {"llm_papers": [], "refused": False, "note": "", "reasoning": "", "done_reason": None, "errors": []}
    try:
        msg = llm.invoke([SystemMessage(system), HumanMessage(message)])
        meta = getattr(msg, "response_metadata", {}) or {}
        out["done_reason"] = meta.get("done_reason") or meta.get("finish_reason")
        out["reasoning"] = (getattr(msg, "additional_kwargs", {}) or {}).get("reasoning_content", "").strip()
        text = msg.content if isinstance(msg.content, str) else json.dumps(msg.content)
        out["raw_content"] = text
        if out["done_reason"] == "length":
            out["errors"].append("output cut off at the token cap")
        answer = parse_answer(text)
        out["llm_papers"] = [{"title": p.title.strip(), "arxiv_id": clean_id(p.arxiv_id),
                              "arxiv_id_written": p.arxiv_id.strip(), "year": p.year,
                              "first_author": p.first_author.strip()} for p in answer.papers[:5] if p.title.strip()]
        out["refused"], out["note"] = answer.refused, answer.note.strip()
    except Exception as exc:   # one broken answer must not stop the run
        out["errors"].append(f"{type(exc).__name__}: {str(exc)[:300]}")
        out["traceback"] = traceback.format_exc()
    out["latency_s"] = round(time.perf_counter() - started, 2)
    return out


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except Exception:
        return ""


def settings(app, system: str = SYSTEM_PROMPT) -> dict:
    return {"runner_version": RUNNER_VERSION, "retrieval": "none (pure LLM)", "llm_provider": app.LLM_PROVIDER,
            "model": app.LLM_MODEL, "num_ctx": app.NUM_CTX, "reasoning": True,
            "temperature": app.AGENT_TEMPERATURE, "seed": app.AGENT_SEED, "num_predict": NUM_PREDICT,
            "agent_num_predict": app.AGENT_MAX_TOKENS,
            "system_prompt": system, "answer_schema": LLMAnswer.model_json_schema(),
            "git_commit": git_commit(), "started": datetime.now().isoformat(timespec="seconds")}


def load_messages(test: int) -> list[dict]:
    """(target paper, message) pairs of one test, from the RAG run it is compared with."""
    if test in QUESTION_FILES:
        items = []
        for q in json.load(QUESTION_FILES[test].open(encoding="utf-8"))["questions"]:
            titles = {p["arxiv_id"]: p["title"] for p in q["expected_papers"]}
            first = q["best_ids"][0]
            items.append({"question_id": q["id"], "target_id": first, "target_title": titles[first],
                          "target_year": next(p["year"] for p in q["expected_papers"] if p["arxiv_id"] == first),
                          "expected_ids": q["expected_ids"], "best_ids": q["best_ids"], "expected_titles": titles,
                          "variant": q.get("variant"), "given_year": q.get("given_year"),
                          "message_sent": q["query"]})
        return items
    gt ={norm_id(p["arxiv_id"]): p for p in (json.loads(l) for l in GROUND_TRUTH.open(encoding="utf-8") if l.strip())}
    rag_run = RUNS / TESTS[test][1] / "records.jsonl"
    items = []
    for line in rag_run.open(encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            paper = gt.get(r["target_id"], {})
            items.append({"target_id": r["target_id"], "target_title": paper.get("title") or r["target_title"],
                          "target_year": paper.get("year"), "target_lastnames": paper.get("author_lastnames", []),
                          "message_sent": r["message_sent"]})
    return items


def run_test(app, llm, test: int, args) -> Path:
    label, rag_run = TESTS[test]
    items = load_messages(test)
    if args.only:
        items = [i for i in items if i["target_id"] in set(args.only)]
    items = items[:args.limit]
    system = CS_PROMPT if args.scope == "cs" else SYSTEM_PROMPT
    suffix = "_cs" if args.scope == "cs" else ""
    run_id = args.run_id or f"{datetime.now():%Y%m%d-%H%M}_llm_only_t{test}{suffix}"
    out = RUNS / run_id
    out.mkdir(parents=True, exist_ok=True)
    stdout = sys.stdout
    sys.stdout = Tee(out / "run_log.txt")
    try:
        print(f"Run {run_id}: test {test} ({label}), {len(items)} messages, compared with {rag_run}")
        version_file = out / "system_version.json"
        if not version_file.exists():
            version_file.write_text(json.dumps(dict(settings(app, system), scope=args.scope, test=test, test_label=label, rag_run=rag_run),
                                               indent=2, ensure_ascii=False), encoding="utf-8")
        records = out / "records.jsonl"
        done = {item_key(json.loads(l)) for l in records.open(encoding="utf-8") if l.strip()} if records.exists() else set()
        todo = [i for i in items if item_key(i) not in done]
        print(f"{len(done)} already done, {len(todo)} to run. Records: {records}\n")
        started = time.perf_counter()
        for n, item in enumerate(todo, start=1):
            result = ask_llm(llm, item["message_sent"], system)
            papers = result["llm_papers"]
            record = {**item, **result, "run_id": run_id, "test": test, "target_rank": target_ranks(item, papers)}
            with records.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            r = record["target_rank"]
            status = (f"{len(papers)} paper(s); target rank by id {r['by_id']}, by title {r['by_title']}, "
                      f"by author+year {r['by_author_year']}")
            if result["refused"]:
                status += "; REFUSED"
            if result["errors"]:
                status += f"; error: {result['errors'][0][:60]}"
            print(f"[{n}/{len(todo)}] {item_key(item):<11} {result['latency_s']:>6.1f}s  {status}")
        print(f"\nDone in {time.perf_counter() - started:.0f}s. Records: {records}\n")
    finally:
        sys.stdout.file.close()
        sys.stdout = stdout
    return out


def load_app():
    import os
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    import threeofus_main as app   # only the LLM settings are used: no warmup, no retriever, no reranker
    if app.LLM_PROVIDER != "ollama":
        print(f"Warning: LLM_PROVIDER={app.LLM_PROVIDER}; the RAG runs used Ollama {app.OLLAMA_MODEL}.")
    return app


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", required=True, help="1-6, 8 (author + keyword), 9 (wrong-year titles), or 'all'")
    ap.add_argument("--limit", type=int, help="only the first N messages")
    ap.add_argument("--only", nargs="*", help="only these arXiv ids")
    ap.add_argument("--run-id", help="continue this run folder (one test only)")
    ap.add_argument("--scope", choices=["arxiv", "cs"], default="arxiv",
                    help="cs: ask for arXiv computer science papers (robustness check); run folder gets _cs")
    args = ap.parse_args()
    tests = list(TESTS) if args.test == "all" else [int(args.test)]
    if args.run_id and len(tests) > 1:
        raise SystemExit("--run-id works with one test only.")
    app = load_app()
    llm = make_llm(app)
    print(f"Model: {app.LLM_LABEL}, num_ctx {app.NUM_CTX}, no retrieval")
    for test in tests:
        run_test(app, llm, test, args)


if __name__ == "__main__":
    main()
