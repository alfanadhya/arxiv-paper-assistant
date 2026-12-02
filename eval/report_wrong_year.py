"""HTML results page for a run of the wrong-year title test (eval_final/wrong_year_title_questions.json),
optionally compared with a baseline run. Reads only run folders; no models, Qdrant or Ollama.

    python -X utf8 eval/report_wrong_year.py eval/runs/<run_id>
    python -X utf8 eval/report_wrong_year.py eval/runs/<run_id> --baseline eval/runs/20261202-1509_wrong_year_agent_pm1
    python -X utf8 eval/report_wrong_year.py eval/runs/<run_id> --out eval_final/wrong_year_results_mine.html
    python -X utf8 eval/report_wrong_year.py eval/runs/20261202-1509_wrong_year_agent_pm1 --compare         --out eval_final/wrong_year_results_20261202.html

--compare adds a section comparing RAG with the qwen3:4b and Sonnet 5.5 + search baselines (newest
eval/runs/*_llm_only_t9 and *_claude_sonnet_web_t9; see eval/compare_baselines_new_tests.py). It looks up the
arXiv ids the baselines wrote in Qdrant (--no-qdrant to skip).

Default output: <run folder>/wrong_year_results.html. Protocol: eval_final/wrong_year_title_protocol.md.
"""

import argparse
import html
import json
import sys
from pathlib import Path

EVAL = Path(__file__).resolve().parent
ROOT = EVAL.parent
sys.path.insert(0, str(EVAL))
from analyze_wrong_year import QUESTIONS, VARIANTS, lost_at, year_filter   # noqa: E402

CSS_SOURCE = EVAL / "rag_vs_llm_20261201.html"   # reuse the style of the other result pages
FALLBACK_CSS = ("body{font-family:system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;"
                "line-height:1.5}table{border-collapse:collapse;margin:1rem 0}td,th{border:1px solid #ccc;"
                "padding:.3rem .6rem;text-align:left}.cards{display:flex;gap:1rem;flex-wrap:wrap}"
                ".kpis{display:flex;gap:1rem;flex-wrap:wrap}.kpi{border:1px solid #ccc;border-radius:8px;padding:.8rem 1rem}.value{font-size:1.4rem;font-weight:600}")
LABEL = {"correct": "Correct year (control)", "no_year": "No year (control)", "plus1": "Year + 1",
         "minus1": "Year − 1"}
e = html.escape


def load(run: Path):
    recs = {}
    for line in (run / "records.jsonl").open(encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            recs[r["question_id"]] = r
    version = json.loads((run / "system_version.json").read_text(encoding="utf-8"))
    for r in recs.values():
        r["_cutoff"] = version.get("rerank_cutoff")
    return recs, version


def found(r) -> bool:
    return bool(r and not r["crashed"] and r["shown_expected"])


def cell(r, q) -> str:
    if r is None:
        return "not run"
    if r["crashed"]:
        return "CRASH"
    st = lost_at(r, q["expected_ids"][0])
    return ('<span class="pill good">found</span>' if st == "shown"
            else f'<span class="pill bad">missed</span> {e(st)}')


def miss_reason(r, q) -> str:
    """Why an expected paper was not shown, in plain words."""
    st = lost_at(r, q["expected_ids"][0])
    notes = [f"lost at {st}"]
    year = q["true_year"]
    open_range = [s for s in r["searches"] if bool(s.get("year_from")) != bool(s.get("year_to"))]
    if q["given_year"] and open_range:
        notes.append(f"the agent searched an open range ({year_filter(r)}) instead of the single year "
                     f"{q['given_year']}, so the ±1 rule did not apply")
    if any((s.get("year_from") and year < s["year_from"]) or (s.get("year_to") and year > s["year_to"])
           for s in r["searches"]):
        notes.append(f"a year filter left out the true year {year}")
    if st.startswith("N+2"):
        notes.append("it scored above the cutoff but ranked below the 5 candidate slots")
    return "; ".join(notes)


def setup_rows(v: dict, run: Path) -> list[tuple[str, str]]:
    llm = v.get("llm", {})
    commit = (v.get("git_commit") or "?")[:7] + (" + uncommitted changes" if v.get("git_dirty_files") else "")
    return [("Run folder", run.name), ("Date", v.get("created", "?")), ("Git commit", commit),
            ("LLM", f"{llm.get('model', '?')} ({llm.get('ollama', {}).get('quantization', '?')})"),
            ("Reranker", v.get("reranker_model", "?")), ("Rerank cutoff", str(v.get("rerank_cutoff"))),
            ("Candidate slots (N+2)", str(v.get("agent_candidates"))),
            ("Qdrant", f"{v.get('qdrant', {}).get('collection', '?')}, "
                       f"{v.get('qdrant', {}).get('points_count', '?'):,} points"),
            ("Machine", f"{v.get('machine', {}).get('cuda', '?')}, Python {v.get('machine', {}).get('python', '?')}")]


def table(head: list[str], rows: list[list[str]]) -> str:
    return ("<table><thead><tr>" + "".join(f"<th>{h}</th>" for h in head) + "</tr></thead><tbody>"
            + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
            + "</tbody></table>")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--baseline", type=Path, help="run folder to compare against")
    ap.add_argument("--out", type=Path, help="output HTML (default: <run>/wrong_year_results.html)")
    ap.add_argument("--compare", action="store_true", help="add the RAG vs qwen3:4b vs Sonnet 5.5 + search section")
    ap.add_argument("--no-qdrant", action="store_true", help="with --compare: skip the arXiv id lookup")
    args = ap.parse_args()

    qs = {q["id"]: q for q in json.load(QUESTIONS.open(encoding="utf-8"))["questions"]}
    recs, version = load(args.run)
    base, bversion = load(args.baseline) if args.baseline else ({}, {})
    groups = sorted({q["paper_group"] for q in qs.values()})

    def count(rs, variant):
        ids = [i for i, q in qs.items() if q["variant"] == variant]
        return sum(found(rs.get(i)) for i in ids), sum(i in rs for i in ids)

    wrong = [i for i, q in qs.items() if not q["is_control"]]
    wrong_found = sum(found(recs.get(i)) for i in wrong)
    mention = sum(1 for i in wrong if recs.get(i) and not recs[i]["crashed"]
                  and str(qs[i]["true_year"]) in (recs[i].get("answer") or ""))
    crashed = sum(1 for r in recs.values() if r["crashed"])
    agent = sum(1 for r in recs.values() if r.get("mode") == "agent")
    c_ok, c_n = count(recs, "correct")
    n_ok, n_n = count(recs, "no_year")

    parts = [f"<h1>Wrong-year title test: results</h1>",
             "<p>Can the app find a paper from its exact title when the user gives the wrong year? Each of 10 "
             "papers is asked four times with the same wording, <code>find me the paper \"&lt;title&gt;\" from "
             "&lt;year&gt;</code>: with the correct year, with no year, with the year + 1 and with the year − 1. "
             "The message has no <code>search=</code> or <code>title=</code> key, so the app takes the agent "
             "route and the LLM sets the year filter.</p>",
             "<p><b>Year relaxation.</b> The agent may relax a single year to ±1: a year written in words "
             "(not with the <code>year=</code> key) is searched as that year − 1 to + 1. arXiv dates a paper by "
             "its first version, which is often a year before the conference or journal (e.g. Auto-Encoding "
             "Variational Bayes: arXiv 2013, ICLR 2014), so users are often one year off. A year typed with "
             "<code>year=</code> stays exact.</p>",
             '<div class="kpis">'
             f'<div class="kpi"><div class="value">{len(recs)} / {len(qs)}</div><div class="label">test questions run (10 papers × 4)</div></div>'
             f'<div class="kpi"><div class="value">{wrong_found} / {len(wrong)}</div><div class="label">found with a wrong year (±1)</div></div>'
             f'<div class="kpi"><div class="value">{c_ok} / {c_n}</div><div class="label">found with the correct year</div></div>'
             f'<div class="kpi"><div class="value">{n_ok} / {n_n}</div><div class="label">found with no year</div></div>'
             f'<div class="kpi"><div class="value">{mention} / {len(wrong)}</div><div class="label">wrong-year answers that name the real '
             f'year</div></div></div>',
             f"<p>Route check: {agent}/{len(recs)} questions took the agent route; {crashed} crashed.</p>"]

    parts.append("<h2>1. Setup</h2>")
    if args.baseline:
        b = dict(setup_rows(bversion, args.baseline))
        parts.append(table(["", "This run", "Baseline"],
                           [[k, e(v), e(b.get(k, ""))] for k, v in setup_rows(version, args.run)]))
    else:
        parts.append(table(["", "This run"], [[k, e(v)] for k, v in setup_rows(version, args.run)]))

    parts.append("<h2>2. Found per variant</h2>")
    head = ["Variant", "Found"] + (["Baseline", "Change"] if args.baseline else []) + ["Other paper shown",
                                                                                      "Nothing shown"]
    rows = []
    for v in VARIANTS:
        ok, n = count(recs, v)
        ids = [i for i, q in qs.items() if q["variant"] == v and recs.get(i) and not recs[i]["crashed"]]
        row = [LABEL[v], f"{ok}/{n}"]
        if args.baseline:
            bok, bn = count(base, v)
            row += [f"{bok}/{bn}", f"{ok - bok:+d}" if n and bn else ""]
        row += [str(sum(bool(recs[i]["shown_other"]) for i in ids)),
                str(sum(not recs[i]["stages"]["llm_selected"] for i in ids))]
        rows.append(row)
    parts.append(table(head, rows))
    parts.append("<p>“Other paper shown” counts answers that also showed a paper that is not the expected one; "
                 "most are look-alike titles shown next to the right paper.</p>")

    parts.append("<h2>3. Per paper</h2>")
    rows = []
    for g in groups:
        q0 = qs[f"{g}_correct"]
        row = [g, f"{e(q0['title'])} ({q0['true_year']})", q0["title_type"]]
        for v in VARIANTS:
            q = qs[f"{g}_{v}"]
            c = cell(recs.get(q["id"]), q)
            if args.baseline and q["id"] in base:
                bc = cell(base[q["id"]], q)
                if found(base[q["id"]]) != found(recs.get(q["id"])):
                    c += " <i>(baseline: " + ("found" if found(base[q["id"]]) else "missed") + ")</i>"
            row.append(c)
        rows.append(row)
    parts.append(table(["Group", "Paper (v1 year)", "Title type"] + [LABEL[v] for v in VARIANTS], rows))
    parts.append("<p>Title type: how many other papers look like the title when it is searched with no filter "
                 "(specific: 1–5 score ≥ 0.7, medium: about 12, generic: 18–32).</p>")

    if args.baseline:
        changed = [i for i in qs if i in recs and i in base and found(recs[i]) != found(base[i])]
        parts.append("<h2>4. Changes from the baseline</h2>")
        parts.append(table(["Question", "Baseline", "This run"],
                           [[i, "found" if found(base[i]) else "missed", "found" if found(recs[i]) else "missed"]
                            for i in changed]) if changed else "<p>No question changed between found and "
                                                               "missed.</p>")

    n = 5 if args.baseline else 4
    parts.append(f"<h2>{n}. Missed papers</h2>")
    rows = [[i, e(qs[i]["query"]), e(year_filter(recs[i])), e(miss_reason(recs[i], qs[i])),
             e("; ".join(f"{p} {recs[i]['titles'].get(p, '')}" for p in recs[i]["stages"]["llm_selected"]) or "-")]
            for i in qs if recs.get(i) and not recs[i]["crashed"] and not found(recs[i])]
    parts.append(table(["Question", "Query", "Agent year filter", "Why", "Shown instead"], rows)
                 if rows else "<p>None.</p>")

    parts.append(f"<h2>{n + 1}. All questions</h2>")
    rows = []
    for i, q in qs.items():
        r = recs.get(i)
        if not r or r["crashed"]:
            rows.append([i, e(q["query"]), "", "CRASH" if r else "not run", "", ""])
            continue
        others = "; ".join(f"{p} {r['titles'].get(p, '')[:60]}" for p in r["shown_other"]) or "-"
        rows.append([i, e(q["query"]), e(year_filter(r)), "yes" if found(r) else "<b>no</b>", e(others),
                     f"{r['latency_s']:.0f} s"])
    parts.append(table(["Question", "Query", "Agent year filter", "Found", "Other papers shown", "Time"], rows))

    if args.compare:
        from compare_baselines_new_tests import section
        parts.append(section(9, str(n + 2), not args.no_qdrant))
        n += 1
    parts.append(f"<h2>{n + 2}. How to run this test</h2>"
                 "<pre>python -X utf8 eval/run_author_keyword.py --questions eval_final/wrong_year_title_questions.json "
                 "--name wrong_year_agent --tag &lt;your_setup&gt;\n"
                 "python -X utf8 eval/analyze_wrong_year.py eval/runs/&lt;run_id&gt;\n"
                 "python -X utf8 eval/report_wrong_year.py eval/runs/&lt;run_id&gt; "
                 "--baseline eval/runs/20261202-1509_wrong_year_agent_pm1</pre>"
                 "<p>Full steps: <code>eval_final/wrong_year_title_protocol.md</code>.</p>")

    css = FALLBACK_CSS
    if CSS_SOURCE.exists():
        text = CSS_SOURCE.read_text(encoding="utf-8")
        if "<style>" in text:
            css = text[text.index("<style>") + 7: text.index("</style>")]
    page = (f"<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
            f"<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
            f"<title>Wrong-year title test: results</title><style>{css}</style></head><body><main>"
            + "\n".join(parts) + "</main></body></html>")
    out = args.out or args.run / "wrong_year_results.html"
    out.write_text(page, encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
