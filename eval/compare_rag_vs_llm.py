"""Compare the RAG runs with the pure-LLM runs (eval/run_llm_only.py, eval/input_cleaning_evaluation/llm_only.py)
and write the result as an HTML page in the style of eval/test_summary_20261121.html.

"Found":
    RAG       the target paper was picked and shown to the user (target_rank.llm_selected)
    LLM, id   the model named the target's arXiv id among its (up to 5) papers  <- the like-for-like measure:
              the RAG app always shows the real paper with its real link
    LLM, title     ... or wrote a matching title (lowercase, punctuation removed, difflib ratio >= 0.9)
    (first author + year was also checked: it never found a paper the title check missed, so it is not reported)

Wrong ids: every arXiv id the model wrote is looked up in our Qdrant collection (read only). "different paper" = the
id exists but its title is another paper's; "not in corpus" = no such id among our 1.1M CS papers (it may still be
a real non-CS paper, or made up). Needs Qdrant; without it the check is skipped and the page says so. Lookups are
cached in eval/runs/llm_only_id_check.json.

Run from the project folder:
    python -X utf8 eval/compare_rag_vs_llm.py                 # newest pure-LLM run of each test
    python -X utf8 eval/compare_rag_vs_llm.py --no-qdrant     # skip the id check
Output: eval/rag_vs_llm_<date>.html and eval/rag_vs_llm_<date>.tsv (one row per paper and test)
"""

import argparse
import csv
import html
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

EVAL = Path(__file__).resolve().parent
ROOT = EVAL.parent
sys.path.insert(0, str(EVAL))
from run_eval import RUNS, norm_id   # noqa: E402
from run_llm_only import GROUND_TRUTH, TESTS, same_title, target_ranks   # noqa: E402

CLEANING = EVAL / "input_cleaning_evaluation"
RAG_CLEANING = CLEANING / "results_20261119.csv"
STYLE_SOURCE = EVAL / "test_summary_20261121.html"
ID_CACHE = RUNS / "llm_only_id_check.json"
COLLECTION = "sebun_bge768_hybrid_full"
NEW_YEARS = 2025   # qwen3 came out in April 2025: papers from this year on are after the model's training data

# Analysis written after reading the results (shown under "Overall picture"); facts above it are computed.
CONCLUSIONS: list[str] = [
    "<strong>Given a title, the qwen3:4b baseline mostly repeats it but cannot point to the paper.</strong> It wrote the correct "
    "title for 14–17 of 22, but the correct arXiv id for only 0–2. Most ids it wrote belong to another paper or to no "
    "paper in our corpus; for BERT it gave 1706.03762, which is “Attention Is All You Need”. The RAG system shows the "
    "real record with its link, so every paper it shows can be opened.",
    "<strong>From a description, the gap is largest.</strong> With the abstract-based questions RAG found 21 of 22; "
    "the qwen3:4b baseline named the correct title for 6 and the correct id for 1. RAG found 20 papers the baseline missed; the "
    "reverse happened 0 times.",
    "<strong>Papers newer than the model are out of its reach.</strong> For the 4 papers from 2025–2026, RAG found all "
    "4 in both the title and the question test; the qwen3:4b baseline gave no correct id, and the correct title for only 1.",
    "<strong>Input checks exist only in the RAG system.</strong> Of the 20 malformed messages the RAG app rejected all "
    "20; the qwen3:4b baseline answered 13 of them as if nothing were wrong and flagged 2. Both refused the 5 out-of-domain "
    "messages.",
    "<strong>Where the qwen3:4b baseline held up:</strong> famous titles (Transformer, PPO) with the correct id, and every paper it "
    "named for a <code>year=</code> message had that year (10 of 10). Neither system did well on the typo cases "
    "(RAG 0 / 5, qwen3:4b baseline 1 / 5); the RAG result there was not looked into for this comparison.",
]

# Analysis of the third column (Claude Sonnet 5.5 + web search on arxiv.org), written after reading its results.
WEB_CONCLUSIONS: list[str] = [
    "<strong>An LLM that can search finds the paper as well as RAG, or better.</strong> Claude Sonnet 5.5 with web search "
    "limited to arxiv.org named the correct id for every paper in tests 1–6 (121 of 121), including the four 2025–2026 "
    "papers. It also handled the typo cases (5 / 5, RAG 0 / 5) and the plain relevance cases (5 / 5, RAG 3 / 5).",
    "<strong>The one paper RAG missed in the question test was a selection miss, not a retrieval miss.</strong> For "
    "DPO the RAG retriever ranked the paper first, but the 4B model did not pick it. Retrieval itself was as good as "
    "the web search on these 22 questions.",
    "<strong>The search LLM has no input rules.</strong> It answered all 20 malformed messages by guessing what was meant; "
    "the RAG app rejected all 20 with a message saying what to fix. Both kept papers out of the out-of-domain answers.",
    "<strong>So the RAG system's value is not higher accuracy than a large model with search.</strong> It is close to "
    "it with a 4B model that runs locally, at no cost per query, without sending queries to an outside service, with "
    "results that repeat run to run and filters that are enforced in the database.",
]

CLEANING_GROUPS = [
    ("Malformed input (too long, duplicate or invalid <code>year=</code>, empty <code>search=</code>)",
     ["query_length_overflow", "duplicate_year_key", "invalid_year_value", "empty_search_value"], "reject"),
    ("Out-of-domain messages", ["out_of_domain"], "refuse"),
    ("Repeated or stray symbols, then found", ["collapse_repeats", "remove_symbols", "symbols_to_spaces"], "find"),
    ("Metadata filters, then found", ["metadata_filters"], "find"),
    ("Typos, then found <span class=\"muted\">(not in the first report)</span>", ["typo"], "find"),
    ("Plain relevance, found <span class=\"muted\">(not in the first report)</span>", ["relevance"], "find"),
]


# --------------------------------------------------------------------------- loading
def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]


def newest(pattern: str) -> Path | None:
    found = [p for p in RUNS.glob(pattern) if (p / "records.jsonl").exists()]
    return max(found, key=lambda p: p.name) if found else None


def ground_truth() -> dict:
    return {norm_id(p["arxiv_id"]): p for p in read_jsonl(GROUND_TRUTH)}


# --------------------------------------------------------------------------- id check (Qdrant, read only)
class IdChecker:
    def __init__(self, use_qdrant: bool):
        self.cache = json.loads(ID_CACHE.read_text(encoding="utf-8")) if ID_CACHE.exists() else {}
        self.client, self.error = None, ""
        if use_qdrant:
            try:
                from qdrant_client import QdrantClient
                from dotenv import load_dotenv
                load_dotenv(ROOT / ".env")
                # 'localhost' is tried over IPv6 first here and every call waits out a 10 s timeout: use 127.0.0.1
                url = os.getenv("QDRANT_URL", "http://localhost:6333").replace("//localhost", "//127.0.0.1")
                self.client = QdrantClient(url=url, api_key=os.getenv("QDRANT_API_KEY"), timeout=10)
                self.client.get_collection(COLLECTION)
            except Exception as exc:
                self.client, self.error = None, f"{type(exc).__name__}: {str(exc)[:120]}"

    @property
    def available(self) -> bool:
        return self.client is not None or bool(self.cache)

    def title_of(self, pid: str) -> str | None:
        """The corpus title of an arXiv id, '' if the id is not in the corpus, None if unknown (no Qdrant).
        Looked up by point id: the ingest script stores each paper under uuid5(NAMESPACE_URL, arxiv id with '/' ->
        '_') (point_id in utils/db_generator_hybrid_gpu.py), so no payload index is needed."""
        if pid in self.cache:
            return self.cache[pid]
        if self.client is None:
            return None
        import uuid
        points = self.client.retrieve(COLLECTION, ids=[str(uuid.uuid5(uuid.NAMESPACE_URL, pid.replace("/", "_")))],
                                      with_payload=True, with_vectors=False)
        title = ""
        if points:
            payload = points[0].payload or {}
            meta = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else payload
            title = str(meta.get("title") or str(payload.get("page_content", "")).split("\n", 1)[0])
        self.cache[pid] = title
        return title

    def verdict(self, paper: dict) -> str:
        """'ok', 'different paper', 'not in corpus', 'no id', or 'not checked'."""
        if not paper["arxiv_id"]:
            return "no id"
        title = self.title_of(paper["arxiv_id"])
        if title is None:
            return "not checked"
        if title == "":
            return "not in corpus"
        return "ok" if same_title(title, paper["title"], 0.8) else "different paper"

    def save(self):
        ID_CACHE.write_text(json.dumps(self.cache, indent=1, ensure_ascii=False, sort_keys=True), encoding="utf-8")


# --------------------------------------------------------------------------- scoring
def score_test(test: int, llm_run: Path, gt: dict, ids: IdChecker) -> dict:
    label, rag_name = TESTS[test]
    rag = {r["target_id"]: r for r in read_jsonl(RUNS / rag_name / "records.jsonl")}
    llm = {r["target_id"]: r for r in read_jsonl(llm_run / "records.jsonl")}
    rows = []
    for pid, r in rag.items():
        paper = gt.get(pid, {})
        l = llm.get(pid)
        row = {"test": test, "paper": pid, "title": paper.get("title") or r["target_title"],
               "year": paper.get("year"), "message": r["message_sent"],
               "rag_selected": None if r.get("crashed") else r["target_rank"].get("llm_selected"),
               "rag_qdrant": None if r.get("crashed") else r["target_rank"].get("qdrant"),
               "llm_done": l is not None}
        if l is not None:
            item = {"target_id": pid, "target_title": row["title"], "target_year": row["year"],
                    "target_lastnames": paper.get("author_lastnames", [])}
            ranks = target_ranks(item, l["llm_papers"])   # recomputed: same rules for every run
            checks = [ids.verdict(p) for p in l["llm_papers"]]
            row.update(llm_id=ranks["by_id"], llm_title=ranks["by_title"],
                       llm_papers=l["llm_papers"], llm_checks=checks, llm_refused=l["refused"], llm_note=l["note"],
                       llm_errors=l["errors"], llm_latency=l["latency_s"])
            if test == 5:   # did the model keep to the year= filter?
                m = re.search(r"year=\s*(\d{4})", r["message_sent"])
                row["year_filter"] = int(m.group(1)) if m else None
                if m and l["llm_papers"]:
                    row["year_kept"] = all(p.get("year") == int(m.group(1)) for p in l["llm_papers"])
        rows.append(row)
    done = [x for x in rows if x["llm_done"]]
    named = [c for x in done for c in x["llm_checks"]]
    return {"test": test, "label": label, "rag_run": rag_name, "llm_run": llm_run.name, "rows": rows,
            "n": len(rows), "n_llm": len(done),
            "rag_found": sum(1 for x in rows if x["rag_selected"]),
            "llm_id": sum(1 for x in done if x["llm_id"]),
            "llm_title": sum(1 for x in done if x["llm_title"]),
            "only_rag": sum(1 for x in done if x["rag_selected"] and not x["llm_id"]),
            "only_llm": sum(1 for x in done if x["llm_id"] and not x["rag_selected"]),
            "named": len(named), "ids_ok": named.count("ok"), "ids_diff": named.count("different paper"),
            "ids_missing": named.count("not in corpus"), "ids_none": named.count("no id"),
            "ids_unchecked": named.count("not checked"),
            "empty_answers": sum(1 for x in done if not x["llm_papers"]),
            "llm_errors": sum(1 for x in done if x["llm_errors"])}


def add_web(result: dict, web_run: Path | None, gt: dict):
    """Third column: Claude Sonnet 5.5 + web search (eval/run_claude_agent.py), scored with the same rules."""
    result["web_run"] = web_run.name if web_run else None
    web = {r["target_id"]: r for r in read_jsonl(web_run / "records.jsonl")} if web_run else {}
    for x in result["rows"]:
        w = web.get(x["paper"])
        x["web_done"] = w is not None
        if w is not None:
            paper = gt.get(x["paper"], {})
            item = {"target_id": x["paper"], "target_title": x["title"], "target_year": x["year"],
                    "target_lastnames": paper.get("author_lastnames", [])}
            x["web_id"] = target_ranks(item, w["llm_papers"])["by_id"]
            x["web_papers"] = w["llm_papers"]
            x["web_searches"] = w.get("searches")
    done = [x for x in result["rows"] if x["web_done"]]
    result["n_web"] = len(done)
    result["web_id"] = sum(1 for x in done if x["web_id"])


def by_year(result: dict) -> dict:
    out = {}
    for name, keep in (("≤ 2024", lambda y: (y or 0) < NEW_YEARS), (f"{NEW_YEARS}–2026", lambda y: (y or 0) >= NEW_YEARS)):
        rows = [x for x in result["rows"] if keep(x["year"]) and x["llm_done"]]
        out[name] = {"n": len(rows), "rag": sum(1 for x in rows if x["rag_selected"]),
                     "llm_id": sum(1 for x in rows if x["llm_id"]),
                     "llm_title": sum(1 for x in rows if x["llm_title"]),
                     "web": sum(1 for x in rows if x.get("web_id")), "n_web": sum(1 for x in rows if x.get("web_done"))}
    return out


def score_cleaning(llm_csv: Path | None, web_csv: Path | None = None) -> dict | None:
    if llm_csv is None or not RAG_CLEANING.exists():
        return None
    rag = {int(r["case"]): r for r in csv.DictReader(RAG_CLEANING.open(encoding="utf-8"))}
    llm = {int(r["case"]): r for r in csv.DictReader(llm_csv.open(encoding="utf-8"))}
    web = {int(r["case"]): r for r in csv.DictReader(web_csv.open(encoding="utf-8"))} if web_csv else {}
    groups = []
    for label, goals, kind in CLEANING_GROUPS:
        cases = [c for c in rag.values() if c["goal"] in goals]
        pairs = [(c, llm.get(int(c["case"]))) for c in cases]
        done = [(c, l) for c, l in pairs if l is not None]
        g = {"label": label, "kind": kind, "n": len(cases), "n_llm": len(done)}
        if kind == "reject":
            g["rag"] = sum(1 for c in cases if c["errors"])
            g["llm"] = sum(1 for _, l in done if l["refused"] == "True")
            g["llm_answered"] = sum(1 for _, l in done if l["final_top5"])
        elif kind == "refuse":
            g["rag"] = sum(1 for c in cases if not c["final_top3"])
            g["llm"] = sum(1 for _, l in done if l["refused"] == "True" or not l["final_top5"])
            g["llm_answered"] = sum(1 for _, l in done if l["final_top5"])
        else:
            g["rag"] = sum(1 for c in cases if c["final_rank"])
            g["llm"] = sum(1 for _, l in done if l["final_rank"])
        wdone = [web[int(c["case"])] for c in cases if int(c["case"]) in web]
        g["n_web"] = len(wdone)
        if kind == "reject":
            g["web"] = sum(1 for w in wdone if w["refused"] == "True")
            g["web_answered"] = sum(1 for w in wdone if w["final_top5"])
        elif kind == "refuse":
            g["web"] = sum(1 for w in wdone if w["refused"] == "True" or not w["final_top5"])
            g["web_answered"] = sum(1 for w in wdone if w["final_top5"])
        else:
            g["web"] = sum(1 for w in wdone if w["final_rank"])
        groups.append(g)
    return {"file": llm_csv.name, "web_file": web_csv.name if web_csv else None, "groups": groups,
            "n": len(rag), "n_llm": len(llm), "n_web": len(web)}


# --------------------------------------------------------------------------- HTML
def esc(x) -> str:
    return html.escape(str(x))


def pill(k: int, n: int) -> str:
    if not n:
        return '<span class="pill">–</span>'
    share = k / n
    cls = "good" if share >= 0.9 else "warn" if share >= 0.6 else "bad"
    return f'<span class="pill {cls}">{k} / {n}</span>'


def rank_cell(rank) -> str:
    return f'<span class="pill good">{rank}</span>' if rank else '<span class="pill bad">–</span>'


def paper_cell(p: dict, check: str) -> str:
    cls = {"ok": "good", "different paper": "bad", "not in corpus": "bad", "no id": "warn"}.get(check, "")
    pid = f'<code>{esc(p["arxiv_id"] or "no id")}</code>'
    return (f'<li><span class="pill {cls}" title="{esc(check)}">{pid}</span> {esc(p["title"])}'
            + (f' <span class="muted">({esc(p["year"])})</span>' if p.get("year") else "")
            + (f' <span class="muted">· {esc(check)}</span>' if check not in ("ok", "not checked") else "") + "</li>")


def style_block() -> str:
    text = STYLE_SOURCE.read_text(encoding="utf-8")
    m = re.search(r"<style>.*?</style>", text, re.S)
    extra = """
  ol.papers { margin: 0; padding-left: 18px; font-size: 13px; }
  ol.papers li { margin: 2px 0; }
  details { margin: 12px 0; }
  summary { cursor: pointer; font-weight: 600; padding: 6px 0; }
  .split { display: inline-block; min-width: 4.5em; }
"""
    return m.group(0).replace("</style>", extra + "</style>")


def build_html(results: list[dict], cleaning: dict | None, ids: IdChecker) -> str:
    today = datetime.now()
    ids_note = ("Each arXiv id the model wrote was looked up in our Qdrant collection." if ids.client or ids.cache
                else f"The id check was skipped (Qdrant not reachable{': ' + esc(ids.error) if ids.error else ''}).")
    parts = [f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RAG vs LLM Baselines</title>
{style_block()}
</head>
<body>
<main>
  <header>
    <h1>RAG system vs the qwen3:4b baseline, and vs an LLM with web search</h1>
    <p>arXiv paper assistant · {today:%d %B %Y} · RAG and the baseline both use <code>qwen3:4b</code> on Ollama with
       the same settings; the only difference is retrieval · third column: Claude Sonnet 5.5 with web search limited to
       arxiv.org · same messages, word for word, as the runs in the testing summary</p>
  </header>
"""]
    # KPI cards
    parts.append('  <section class="kpis" aria-label="Headline results">')
    for r in results:
        web = f' · {r["web_id"]}' if r.get("n_web") else ""
        parts.append(f'    <div class="kpi"><div class="value">{r["rag_found"]} · {r["llm_id"]}{web}</div>'
                     f'<div class="label">RAG · qwen3:4b baseline{" · Sonnet 5.5 + search" if web else ""} (correct id), of {r["n"]}: '
                     f'{esc(r["label"])}</div></div>')
    if cleaning:
        g = cleaning["groups"][0]
        web = f' · {g["web"]}' if g.get("n_web") else ""
        parts.append(f'    <div class="kpi"><div class="value">{g["rag"]} · {g["llm"]}{web}</div>'
                     f'<div class="label">malformed inputs flagged, of {g["n"]}: RAG · qwen3:4b baseline'
                     f'{" · Sonnet 5.5 + search" if web else ""}</div></div>')
    parts.append("  </section>")

    # How to read
    parts.append(f"""
  <h2><span class="num">1</span>How “found” is counted</h2>
  <div class="table-wrap"><table>
    <thead><tr><th>System</th><th>Found when</th></tr></thead>
    <tbody>
      <tr><td>RAG</td><td>The target paper was picked and shown to the user (with its real arXiv link)</td></tr>
      <tr><td>qwen3:4b baseline, correct id</td><td>The model named the target’s arXiv id among its up to 5 papers.
          This is the like-for-like measure: a paper without the correct id cannot be opened</td></tr>
      <tr><td>qwen3:4b baseline, correct title</td><td>The model wrote the target’s title (small spelling differences allowed), whatever id it gave</td></tr>
      <tr><td>Sonnet 5.5 + search, correct id</td><td>Claude Sonnet 5.5 (<code>claude-sonnet-5-5</code>), run as a Claude Code subagent with only web search and
          web fetch, limited to arxiv.org and required to search before answering, named the target’s arXiv id.
          Same prompt and answer format as the qwen3:4b baseline</td></tr>
    </tbody></table></div>
  <p class="muted">We also checked whether the model named the correct first author and year: it never found a paper
     the title check missed, so that count is the same as “correct title” and is not shown.</p>
  <p class="muted">{ids_note} “Different paper” = the id exists but belongs to another paper; “not in corpus” = no such
     id among our 1.1M CS papers (made up, or a non-CS paper).</p>
""")

    # Summary table
    parts.append("""
  <h2><span class="num">2</span>Summary per test set</h2>
  <div class="table-wrap"><table>
    <thead><tr><th>Test</th><th>RAG found</th><th>qwen3:4b baseline correct id</th><th>qwen3:4b baseline correct title</th>
      <th>Sonnet 5.5 + search correct id</th></tr></thead>
    <tbody>""")
    for r in results:
        partial = f' <span class="muted">({r["n_llm"]} of {r["n"]} run)</span>' if r["n_llm"] < r["n"] else ""
        parts.append(f"""
      <tr><td>{esc(r["label"])}{partial}</td><td class="n">{pill(r["rag_found"], r["n"])}</td>
        <td class="n">{pill(r["llm_id"], r["n_llm"])}</td><td class="n">{pill(r["llm_title"], r["n_llm"])}</td>
        <td class="n">{pill(r.get("web_id", 0), r.get("n_web", 0))}</td></tr>""")
    parts.append("    </tbody></table></div>")
    t5 = next((r for r in results if r["test"] == 5), None)
    if t5:
        checked = [x for x in t5["rows"] if x.get("year_kept") is not None]
        if checked:
            parts.append(f'  <p class="muted">Titles plus one filter: in {sum(1 for x in checked if x["year_kept"])} of '
                         f'{len(checked)} <code>year=</code> messages every paper the baseline named had that year. '
                         f'The RAG app applies the filter in Qdrant, so it cannot show a paper from another year.</p>')

    # By year
    yr = [r for r in results if r["test"] in (1, 6)]
    if yr:
        parts.append(f"""
  <h2><span class="num">3</span>Old papers vs papers newer than the model</h2>
  <p class="muted">qwen3 was released in April 2025, so papers from {NEW_YEARS} on cannot be in its training data.
     The RAG system reads them from the database.</p>
  <div class="table-wrap"><table>
    <thead><tr><th>Test</th><th>Papers</th><th>RAG found</th><th>qwen3:4b baseline correct id</th><th>qwen3:4b baseline correct title</th>
      <th>Sonnet 5.5 + search correct id</th></tr></thead>
    <tbody>""")
        for r in yr:
            for name, s in by_year(r).items():
                parts.append(f'      <tr><td>{esc(r["label"])}</td><td><span class="split">{name}</span></td>'
                             f'<td class="n">{pill(s["rag"], s["n"])}</td><td class="n">{pill(s["llm_id"], s["n"])}</td>'
                             f'<td class="n">{pill(s["llm_title"], s["n"])}</td><td class="n">{pill(s["web"], s["n_web"])}</td></tr>')
        parts.append("    </tbody></table></div>")

    # Input cleaning
    if cleaning:
        parts.append(f"""
  <h2><span class="num">4</span>Input cleaning cases</h2>
  <p class="muted"><code>eval/input_cleaning_evaluation/cases.csv</code>, the same 55 queries. RAG:
     <code>results_20261119.csv</code>; qwen3:4b baseline: <code>{esc(cleaning["file"])}</code>
     ({cleaning["n_llm"]} of {cleaning["n"]} run). The qwen3:4b baseline has no input checks: for malformed input the question is
     whether it still answers.{f' Sonnet 5.5 + search: <code>{esc(cleaning["web_file"])}</code> ({cleaning["n_web"]} of {cleaning["n"]} run).' if cleaning.get("web_file") else ""}</p>
  <div class="table-wrap"><table>
    <thead><tr><th>Goal</th><th>RAG</th><th>qwen3:4b baseline</th><th>Sonnet 5.5 + search</th></tr></thead>
    <tbody>""")
        for g in cleaning["groups"]:
            if g["kind"] == "reject":
                rag, llm = (f'{pill(g["rag"], g["n"])} rejected',
                            f'{pill(g["llm"], g["n_llm"])} flagged · answered anyway: {g["llm_answered"]}')
                web = f'{pill(g["web"], g["n_web"])} flagged · answered anyway: {g.get("web_answered", 0)}'
            elif g["kind"] == "refuse":
                rag, llm = (f'{pill(g["rag"], g["n"])} nothing shown',
                            f'{pill(g["llm"], g["n_llm"])} refused or empty · answered: {g["llm_answered"]}')
                web = f'{pill(g["web"], g["n_web"])} refused or empty · answered: {g.get("web_answered", 0)}'
            else:
                rag, llm = f'{pill(g["rag"], g["n"])}', f'{pill(g["llm"], g["n_llm"])} correct id'
                web = f'{pill(g["web"], g["n_web"])} correct id'
            parts.append(f'      <tr><td>{g["label"]}</td><td class="n">{rag}</td><td class="n">{llm}</td>'
                         f'<td class="n">{web}</td></tr>')
        parts.append("    </tbody></table></div>")

    # Overall picture
    n_sec = 5 if cleaning else 4
    total_rag = sum(r["rag_found"] for r in results)
    total_llm = sum(r["llm_id"] for r in results)
    total_n = sum(r["n"] for r in results)
    wrong = sum(r["ids_diff"] + r["ids_missing"] for r in results)
    named = sum(r["named"] for r in results)
    parts.append(f"""
  <h2><span class="num">{n_sec}</span>Overall picture</h2>
  <ul>
    <li><strong>Over tests 1–6:</strong> RAG found {total_rag} of {total_n}; the qwen3:4b baseline named the correct arXiv id in
      {total_llm} of {total_n}.</li>
    <li><strong>Ids written by the qwen3:4b baseline:</strong> {wrong} of {named} pointed to another paper or to no paper in our corpus.</li>""")
    parts += [f"    <li>{c}</li>" for c in CONCLUSIONS]
    if any(r.get("n_web") for r in results):
        total_web = sum(r.get("web_id", 0) for r in results)
        n_web = sum(r.get("n_web", 0) for r in results)
        parts.append(f"""  </ul>
  <h3>Against an LLM with web search</h3>
  <ul>
    <li><strong>Over tests 1–6:</strong> Claude Sonnet 5.5 + arxiv.org search named the correct id in {total_web} of {n_web};
      RAG found {total_rag} of {total_n}.</li>""")
        parts += [f"    <li>{c}</li>" for c in WEB_CONCLUSIONS]
    parts.append("""  </ul>
  <div class="note"><strong>Limits.</strong> 22 papers (11 in test 2, 55 cases in the cleaning set) show the
    direction, not a statistically tested difference. The RAG numbers are those of the testing summary (runs of
    17–22 November, each run’s git commit is in its <code>system_version.json</code>); the app has changed a little since.
    Tests 2–4 differ only in what the RAG app does with the message, so for the qwen3:4b baseline they are near repeats of test 1.
    The Sonnet 5.5 + search column is not a like-for-like comparison: a much larger model, run through Claude Code (its
    own system prompt; temperature and seed cannot be set), and arXiv search results change over time. The test
    questions were written from the abstracts and keep distinctive terms, which makes them easy for a search engine.</div>""")

    # Per paper
    parts.append(f'\n  <h2><span class="num">{n_sec + 1}</span>Per paper</h2>')
    for r in results:
        parts.append(f"""  <details>
    <summary>{esc(r["label"])}: RAG {r["rag_found"]} / {r["n"]}, qwen3:4b baseline {r["llm_id"]} / {r["n_llm"]}{f', Sonnet 5.5 + search {r["web_id"]} / {r["n_web"]}' if r.get("n_web") else ""}</summary>
    <div class="table-wrap"><table>
      <thead><tr><th>Paper</th><th>Year</th><th>RAG shown</th><th>Baseline id</th><th>Baseline title</th><th>Sonnet 5.5 + search id</th><th>Papers the baseline named</th></tr></thead>
      <tbody>""")
        for x in r["rows"]:
            if not x["llm_done"]:
                named_html = '<span class="muted">not run</span>'
            elif not x["llm_papers"]:
                named_html = ('<span class="muted">none' + (f': {esc(x["llm_note"])}' if x["llm_note"] else "")
                              + (f' · error: {esc(x["llm_errors"][0])}' if x["llm_errors"] else "") + "</span>")
            else:
                named_html = '<ol class="papers">' + "".join(paper_cell(p, c) for p, c in zip(x["llm_papers"], x["llm_checks"])) + "</ol>"
            parts.append(f'        <tr><td><code>{x["paper"]}</code><br>{esc(x["title"])}</td><td class="n">{x["year"]}</td>'
                         f'<td class="n">{rank_cell(x["rag_selected"])}</td><td class="n">{rank_cell(x.get("llm_id"))}</td>'
                         f'<td class="n">{rank_cell(x.get("llm_title"))}</td>'
                         f'<td class="n">{rank_cell(x.get("web_id")) if x.get("web_done") else "–"}</td><td>{named_html}</td></tr>')
        parts.append("      </tbody></table></div>\n  </details>")

    # Where
    parts.append(f"""
  <h2><span class="num">{n_sec + 2}</span>Where the results are</h2>
  <div class="table-wrap"><table>
    <thead><tr><th>Test</th><th>RAG</th><th>qwen3:4b baseline</th><th>Sonnet 5.5 + search</th></tr></thead>
    <tbody>""")
    for r in results:
        web = f'<code>eval/runs/{r["web_run"]}/</code>' if r.get("web_run") else "–"
        parts.append(f'      <tr><td>{esc(r["label"])}</td><td><code>eval/runs/{r["rag_run"]}/</code></td>'
                     f'<td><code>eval/runs/{r["llm_run"]}/</code></td><td>{web}</td></tr>')
    if cleaning:
        web = (f'<code>eval/input_cleaning_evaluation/{esc(cleaning["web_file"])}</code>' if cleaning.get("web_file")
               else "–")
        parts.append(f'      <tr><td>Input cleaning cases</td><td><code>eval/input_cleaning_evaluation/{RAG_CLEANING.name}</code></td>'
                     f'<td><code>eval/input_cleaning_evaluation/{esc(cleaning["file"])}</code></td><td>{web}</td></tr>')
    parts.append("""    </tbody></table></div>
  <p class="muted">Sonnet 5.5 + search: <code>eval/run_claude_agent.py</code> with the subagent in
     <code>.claude/agents/arxiv-web-searcher.md</code>.</p>""")
    parts.append("""
  <footer>Generated by <code>eval/compare_rag_vs_llm.py</code> from the evaluation runs in this repository.</footer>
</main>
</body>
</html>
""")
    return "\n".join(parts)


def write_tsv(path: Path, results: list[dict]):
    header = ["test", "paper", "year", "rag_selected", "rag_qdrant", "llm_id", "llm_title", "web_id",
              "llm_ids", "llm_checks", "llm_titles", "message"]
    lines = ["\t".join(header)]
    for r in results:
        for x in r["rows"]:
            vals = [r["test"], x["paper"], x["year"], x["rag_selected"], x["rag_qdrant"], x.get("llm_id"),
                    x.get("llm_title"), x.get("web_id"),
                    ";".join(p["arxiv_id"] for p in x.get("llm_papers", [])), ";".join(x.get("llm_checks", [])),
                    " | ".join(p["title"] for p in x.get("llm_papers", [])), x["message"]]
            lines.append("\t".join("" if v is None else str(v).replace("\t", " ") for v in vals))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-qdrant", action="store_true", help="skip the id lookup (cached lookups are still used)")
    ap.add_argument("--cleaning-csv", help="pure-LLM cleaning results (default: newest results_llm_only_*.csv)")
    args = ap.parse_args()

    gt = ground_truth()
    ids = IdChecker(not args.no_qdrant)
    results = []
    for test in TESTS:
        run = newest(f"*_llm_only_t{test}")
        if run is None:
            print(f"Test {test}: no pure-LLM run yet, skipped")
            continue
        results.append(score_test(test, run, gt, ids))
        r = results[-1]
        add_web(r, newest(f"*_claude_sonnet_web_t{test}"), gt)
        print(f"Test {test} ({r['label']}): RAG {r['rag_found']}/{r['n']}, LLM id {r['llm_id']}/{r['n_llm']}, "
              f"title {r['llm_title']}; ids wrong {r['ids_diff'] + r['ids_missing']} "
              f"of {r['named']}; Sonnet 5.5 + search {r['web_id']}/{r['n_web']}")
    llm_csv = Path(args.cleaning_csv) if args.cleaning_csv else max(CLEANING.glob("results_llm_only_*.csv"), default=None)
    web_csv = max(CLEANING.glob("results_claude_sonnet_web_*.csv"), default=None)
    cleaning = score_cleaning(llm_csv, web_csv)
    ids.save()
    if ids.error:
        print(f"Id check: Qdrant not reachable ({ids.error}); uncached ids are 'not checked'.")

    stamp = f"{datetime.now():%Y%m%d}"
    out = EVAL / f"rag_vs_llm_{stamp}.html"
    out.write_text(build_html(results, cleaning, ids), encoding="utf-8")
    write_tsv(EVAL / f"rag_vs_llm_{stamp}.tsv", results)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
