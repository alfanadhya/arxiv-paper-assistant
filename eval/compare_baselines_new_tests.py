"""RAG vs the two baselines on the two newer test sets, as an HTML section for their results pages:

    test 8  author + keyword questions   eval_final/author_keyword_results_20261202.html
    test 9  wrong-year titles            eval_final/wrong_year_results_20261202.html

Baselines (same messages as the RAG run, word for word):
    qwen3:4b, no retrieval            eval/run_llm_only.py --test 8 / 9         -> eval/runs/*_llm_only_t8, _t9
    Claude Sonnet 5.5 + web search    eval/run_claude_agent.py record --test 8 / 9 -> eval/runs/*_claude_sonnet_web_t8, _t9

Scoring (same rules as eval/compare_rag_vs_llm.py):
    RAG          an expected paper was shown to the user (shown_expected)
    correct ID   the model wrote the arXiv id of an expected paper among its (up to 5) papers
    correct title  ... or wrote its title (lowercase, punctuation removed, difflib ratio >= 0.9)
    Test 9: a paper counts as found whatever year the model gave; the year is what the test varies.
Every arXiv id a baseline wrote is looked up in our Qdrant collection (read only, cached in
eval/runs/llm_only_id_check.json), as in compare_rag_vs_llm.py.

    python -X utf8 eval/compare_baselines_new_tests.py              # writes the section into the author + keyword page
    python -X utf8 eval/compare_baselines_new_tests.py --no-qdrant  # skip the id lookup (cached lookups still used)
The wrong-year page is built by eval/report_wrong_year.py, which calls section() from here (--compare).
The author + keyword page is hand-written: the section goes between <!-- baselines:start --> and
<!-- baselines:end --> (added before <footer> the first time), so rerunning replaces it.
"""

import argparse
import html
import json
import re
import sys
from pathlib import Path

EVAL = Path(__file__).resolve().parent
ROOT = EVAL.parent
sys.path.insert(0, str(EVAL))
from run_eval import RUNS                                   # noqa: E402
from run_llm_only import QUESTION_FILES, TESTS, same_title  # noqa: E402
from compare_rag_vs_llm import IdChecker                    # noqa: E402

AK_PAGE = ROOT / "eval_final" / "author_keyword_results_20261202.html"
START, END = "<!-- baselines:start -->", "<!-- baselines:end -->"
VARIANTS = [("correct", "Correct year (control)"), ("no_year", "No year (control)"),
            ("plus1", "Year + 1"), ("minus1", "Year − 1")]
e = html.escape


# --------------------------------------------------------------------------- loading
def read(path: Path) -> dict:
    """question_id -> record."""
    out = {}
    for line in (path / "records.jsonl").open(encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            out[r["question_id"]] = r
    return out


def newest(pattern: str) -> Path | None:
    runs = sorted(p for p in RUNS.glob(pattern) if (p / "records.jsonl").exists())
    return runs[-1] if runs else None


def load(test: int) -> dict:
    qs = json.load(QUESTION_FILES[test].open(encoding="utf-8"))["questions"]
    llm, web = newest(f"*_llm_only_t{test}"), newest(f"*_claude_sonnet_web_t{test}")
    return {"test": test, "questions": qs, "rag_run": RUNS / TESTS[test][1], "llm_run": llm, "web_run": web,
            "rag": read(RUNS / TESTS[test][1]), "llm": read(llm) if llm else {}, "web": read(web) if web else {}}


# --------------------------------------------------------------------------- scoring
def base_hits(r: dict | None, q: dict, by_title: bool) -> list[str]:
    """Expected papers the baseline named: by id, or (by_title) by id or title."""
    if not r:
        return []
    papers = r["llm_papers"]
    titles = {p["arxiv_id"]: p["title"] for p in q["expected_papers"]}
    return [pid for pid in q["expected_ids"]
            if any(p["arxiv_id"] == pid or (by_title and same_title(p["title"], titles[pid])) for p in papers)]


def base_correct_named(r: dict | None, q: dict, by_title: bool) -> int:
    """How many of the papers the baseline named are expected papers."""
    if not r:
        return 0
    titles = [p["title"] for p in q["expected_papers"]]
    return sum(1 for p in r["llm_papers"]
               if p["arxiv_id"] in q["expected_ids"] or (by_title and any(same_title(p["title"], t) for t in titles)))


def rag_hits(r: dict | None) -> list[str]:
    return list(r["shown_expected"]) if r and not r.get("crashed") else []


def id_checks(d: dict, side: str, ids: IdChecker) -> dict:
    """Every paper a baseline named, sorted into: expected paper, other real paper, id of a different paper,
    id not in our corpus, no id."""
    counts = {"named": 0, "expected": 0, "other": 0, "different": 0, "missing": 0, "no id": 0, "not checked": 0}
    for q in d["questions"]:
        r = d[side].get(q["id"])
        for p in (r or {}).get("llm_papers", []):
            counts["named"] += 1
            if p["arxiv_id"] in q["expected_ids"]:
                counts["expected"] += 1
                continue
            v = ids.verdict(p)
            counts[{"ok": "other", "different paper": "different", "not in corpus": "missing",
                    "no id": "no id"}.get(v, "not checked")] += 1
    return counts


def mean_time(recs: dict) -> str:
    t = [r["latency_s"] for r in recs.values() if r.get("latency_s") is not None]
    return f"{sum(t) / len(t):.0f} s" if t else "–"


# --------------------------------------------------------------------------- HTML
def pill(k: int, n: int) -> str:
    if not n:
        return '<span class="pill">–</span>'
    cls = "good" if k / n >= 0.9 else "warn" if k / n >= 0.6 else "bad"
    return f'<span class="pill {cls}">{k} / {n}</span>'


def table(head: list[str], rows: list[list[str]]) -> str:
    return ('<div class="table-wrap"><table><thead><tr>' + "".join(f"<th>{h}</th>" for h in head)
            + "</tr></thead><tbody>" + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>"
                                               for row in rows) + "</tbody></table></div>")


SUMMARY_HEAD = ["Test", "RAG found", "qwen3:4b LLM correct ID", "qwen3:4b LLM correct title",
                "Sonnet 5.5 + search correct ID"]


def named_list(r: dict | None, q: dict) -> str:
    if not r:
        return '<span class="muted">not run</span>'
    if not r["llm_papers"]:
        return '<span class="muted">nothing named</span>'
    items = []
    for p in r["llm_papers"]:
        ok = p["arxiv_id"] in q["expected_ids"]
        pid = f'<code>{e(p["arxiv_id"] or "no id")}</code>'
        items.append(f'<li><span class="pill {"good" if ok else "bad"}">{pid}</span> {e(p["title"])}'
                     + (f' <span class="muted">({e(str(p["year"]))})</span>' if p.get("year") else "") + "</li>")
    return '<ol class="papers">' + "".join(items) + "</ol>"


def setup_note(d: dict) -> str:
    def name(p):
        return f"<code>eval/runs/{e(p.name)}</code>" if p else "<i>not run yet</i>"
    return ("<p>Both baselines got the RAG run's messages word for word, one message at a time with no history. "
            "<b>qwen3:4b LLM</b>: the same model and settings as the RAG agent, with no database, no search and "
            "no tools, so it answers from memory (" + name(d["llm_run"]) + "). <b>Sonnet 5.5 + search</b>: Claude "
            "Sonnet 5.5 run as a Claude Code subagent whose only tools are web search and fetch limited to arxiv.org, "
            "one fresh subagent per message (" + name(d["web_run"]) + "). RAG run: " + name(d["rag_run"]) + ".</p>"
            "<p>Each baseline lists up to 5 papers. <b>Correct ID</b>: it wrote the arXiv id of an expected paper; this "
            "is the like-for-like measure, since the RAG app always shows the real record with its link. <b>Correct "
            "title</b>: it wrote the id or the title of an expected paper.</p>")


def caveat() -> str:
    return ('<p class="note">Sonnet 5.5 + search ran through Claude Code, not the Claude API: Claude Code adds its own '
            "system prompt, and temperature, seed and output length cannot be set. Web search results change over "
            "time, so a rerun can differ. Its times are the subagent's wall-clock time and include the searches.</p>")


def id_table(d: dict, ids: IdChecker) -> str:
    rows = []
    for side, label in (("llm", "qwen3:4b LLM"), ("web", "Sonnet 5.5 + search")):
        c = id_checks(d, side, ids)
        rows.append([label, str(c["named"]), str(c["expected"]), str(c["other"]), str(c["different"]),
                     str(c["missing"]), str(c["no id"]) + (f' <span class="muted">({c["not checked"]} not checked)</span>'
                                                           if c["not checked"] else "")])
    note = ("Each id that is not an expected paper was looked up in our Qdrant collection. <b>Other real paper</b>: "
            "the id is in the corpus and its title matches what the model wrote. <b>Id of a different paper</b>: the "
            "id exists but belongs to another title. <b>Not in our corpus</b>: no such id among our CS papers "
            "(made up, or a real non-CS paper).")
    if not ids.available:
        note += " The lookup was skipped (Qdrant not reachable), so those ids are counted as not checked."
    return (table(["System", "Papers named", "Expected paper", "Other real paper", "Id of a different paper",
                   "Not in our corpus", "No id"], rows) + f'<p class="muted">{note}</p>')


def section_ak(d: dict, ids: IdChecker, num: str) -> str:
    qs, rag, llm, web = d["questions"], d["rag"], d["llm"], d["web"]
    n_exp = sum(len(q["expected_ids"]) for q in qs)
    n_best = sum(len(q["best_ids"]) for q in qs)

    def total(fn):
        return sum(len(fn(q)) for q in qs)

    def best(fn):
        return sum(len(set(fn(q)) & set(q["best_ids"])) for q in qs)

    def anyq(fn):
        return sum(bool(fn(q)) for q in qs)

    rag_f = lambda q: rag_hits(rag.get(q["id"]))
    llm_id = lambda q: base_hits(llm.get(q["id"]), q, False)
    llm_t = lambda q: base_hits(llm.get(q["id"]), q, True)
    web_id = lambda q: base_hits(web.get(q["id"]), q, False)

    rag_shown = sum(len(rag_hits(rag.get(q["id"]))) + len((rag.get(q["id"]) or {}).get("shown_other", []))
                    for q in qs)
    llm_named = sum(len((llm.get(q["id"]) or {}).get("llm_papers", [])) for q in qs)
    web_named = sum(len((web.get(q["id"]) or {}).get("llm_papers", [])) for q in qs)
    def found_cell(fn, best_only: bool) -> str:
        # main figure: questions with at least one hit; below it, how many papers were found
        if best_only:
            nq = sum(bool(set(fn(q)) & set(q["best_ids"])) for q in qs)
            sub = f"{best(fn)} / {n_best} best papers"
        else:
            nq, sub = anyq(fn), f"{total(fn)} / {n_exp} papers"
        return f'{pill(nq, len(qs))}<br><span class="muted">{sub}</span>'

    def wrong_cell(correct: int, shown: int, verb: str) -> str:
        wrong = shown - correct
        cls = "good" if wrong == 0 else "warn" if wrong / max(shown, 1) < 0.4 else "bad"
        return f'<span class="pill {cls}">{wrong}</span><br><span class="muted">of {shown} {verb}</span>'

    rows = [
        ["Any correct paper found", found_cell(rag_f, False), found_cell(llm_id, False), found_cell(llm_t, False),
         found_cell(web_id, False)],
        ["Best paper found", found_cell(rag_f, True), found_cell(llm_id, True), found_cell(llm_t, True),
         found_cell(web_id, True)],
        ["Wrong papers shown or named", wrong_cell(total(rag_f), rag_shown, "shown"),
         wrong_cell(sum(base_correct_named(llm.get(q["id"]), q, False) for q in qs), llm_named, "named"),
         wrong_cell(sum(base_correct_named(llm.get(q["id"]), q, True) for q in qs), llm_named, "named"),
         wrong_cell(sum(base_correct_named(web.get(q["id"]), q, False) for q in qs), web_named, "named")],
        ["Mean time per question", mean_time(rag), mean_time(llm), mean_time(llm) + " (same run)", mean_time(web)],
    ]
    detail = []
    for q in qs:
        k = len(q["expected_ids"])
        detail.append([f"<b>{e(q['id'])}</b>", f"“{e(q['query'])}”",
                       pill(len(rag_f(q)), k), pill(len(llm_id(q)), k), pill(len(llm_t(q)), k), pill(len(web_id(q)), k),
                       named_list(llm.get(q["id"]), q), named_list(web.get(q["id"]), q)])
    return (f'<h2><span class="num">{num}</span>RAG vs qwen3:4b vs Sonnet 5.5 + search</h2>'
            + setup_note(d)
            + table(["Measure", "RAG", "qwen3:4b LLM correct ID", "qwen3:4b LLM correct title",
                     "Sonnet 5.5 + search correct ID"], rows)
            + f"<p>{len(qs)} questions with {n_exp} correct papers in total ({n_best} of them marked best): a "
              "question can have several correct papers. The main figure counts questions where at least one "
              "correct (or best) paper was found; the line below counts the papers. “Wrong papers shown or "
              "named”: for RAG, papers the app showed; for a baseline, papers it listed (up to 5 per question) "
              "that are not a correct paper for the question.</p>"
            + caveat()
            + "<h3>arXiv ids the baselines wrote</h3>" + id_table(d, ids)
            + "<details><summary>Results for each question</summary>"
            + table(["Question", "Query", "RAG", "qwen3:4b ID", "qwen3:4b title", "Sonnet ID",
                     "qwen3:4b named (green = expected)", "Sonnet named (green = expected)"], detail)
            + "</details>")


def section_wy(d: dict, ids: IdChecker, num: str) -> str:
    qs, rag, llm, web = d["questions"], d["rag"], d["llm"], d["web"]

    def count(variant, fn):
        sel = [q for q in qs if q["variant"] == variant]
        return pill(sum(bool(fn(q)) for q in sel), len(sel))

    rag_f = lambda q: rag_hits(rag.get(q["id"]))
    llm_id = lambda q: base_hits(llm.get(q["id"]), q, False)
    llm_t = lambda q: base_hits(llm.get(q["id"]), q, True)
    web_id = lambda q: base_hits(web.get(q["id"]), q, False)
    rows = [[label, count(v, rag_f), count(v, llm_id), count(v, llm_t), count(v, web_id)] for v, label in VARIANTS]
    rows.append(["Mean time per question", mean_time(rag), mean_time(llm), mean_time(llm) + " (same run)", mean_time(web)])

    def yn(hit):
        return '<span class="pill good">yes</span>' if hit else '<span class="pill bad">no</span>'

    detail = [[f"<b>{e(q['id'])}</b>", f"“{e(q['query'])}”", yn(rag_f(q)), yn(llm_id(q)), yn(llm_t(q)), yn(web_id(q)),
               named_list(llm.get(q["id"]), q)] for q in qs]
    return (f"<h2>{num}. RAG vs qwen3:4b vs Sonnet 5.5 + search</h2>"
            + setup_note(d)
            + "<p>A paper counts as found whatever year the system gave it: the question is whether the wrong year "
              "stops the system from finding the paper. The two control rows show whether the paper is found at all "
              "when the year is right or missing.</p>"
            + table(SUMMARY_HEAD, rows)
            + caveat()
            + "<h3>arXiv ids the baselines wrote</h3>" + id_table(d, ids)
            + "<details><summary>Results for each question</summary>"
            + table(["Question", "Query", "RAG", "qwen3:4b ID", "qwen3:4b title", "Sonnet ID",
                     "qwen3:4b named (green = expected)"], detail)
            + "</details>")


def section(test: int, num: str, use_qdrant: bool = True) -> str:
    ids = IdChecker(use_qdrant)
    d = load(test)
    out = section_ak(d, ids, num) if test == 8 else section_wy(d, ids, num)
    ids.save()
    return out


EXTRA_CSS = """
  ol.papers { margin: 0; padding-left: 18px; font-size: 13px; }
  ol.papers li { margin: 2px 0; }
  h3 { font-size: 16px; margin: 24px 0 8px; }
"""


def write_ak(use_qdrant: bool):
    page = AK_PAGE.read_text(encoding="utf-8")
    nums = [int(n) for n in re.findall(r'<h2><span class="num">(\d+)</span>', page.split(START)[0])]
    block = f"{START}\n{section(8, str(max(nums) + 1), use_qdrant)}\n{END}"
    if START in page:
        page = page[:page.index(START)] + block + page[page.index(END) + len(END):]
    else:
        page = page.replace("<footer>", block + "\n\n<footer>", 1)
    if "ol.papers" not in page:
        page = page.replace("</style>", EXTRA_CSS + "</style>", 1)
    AK_PAGE.write_text(page, encoding="utf-8")
    print(f"Wrote {AK_PAGE}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-qdrant", action="store_true", help="skip the id lookup (cached lookups are still used)")
    args = ap.parse_args()
    write_ak(not args.no_qdrant)


if __name__ == "__main__":
    main()
