# Protocol: wrong-year title test on the agent route

Instructions for a developer or an agent (e.g. Claude Code) running this test on their own setup and comparing the result with the baseline. Follow the steps in order.

**What it tests.** Can the app find a paper from its exact title when the user gives the wrong year? Each of 10 papers is asked four times with the same wording, `find me the paper "<title>" from <year>`: with the correct year, with no year, with the year + 1 and with the year − 1. There is no `search=` or `title=` key, so the app takes the agent route and the LLM sets the year filter.

**Year relaxation (in the app).** A single year written in words is searched as that year − 1 to + 1. arXiv dates a paper by its first version, which is often a year before the conference or journal (e.g. Auto-Encoding Variational Bayes: arXiv 2013, ICLR 2014), so users are often one year off. A year typed with `year=` stays exact. The code is in `threeofus_main.py`: `YEAR_KEY_RE` and the `search` tool in `agent_tools`.

## Files

| File | Role |
|---|---|
| `eval_final/wrong_year_title_questions.json` | The 40 questions and their answers |
| `eval_final/wrong_year_title_questions_README.md` | The papers, the variants, the fields |
| `eval/run_author_keyword.py` | Runner: sends the questions to the app and scores them (`--questions` picks this file) |
| `eval/analyze_wrong_year.py` | Prints the result tables of a run folder |
| `eval/report_wrong_year.py` | Writes the HTML results page, optionally compared with the baseline |
| `eval/runs/20261202-1509_wrong_year_agent_pm1/` | **Baseline run** |
| `eval_final/wrong_year_results_20261202.html` | Results page of the baseline |

## Baseline

| | |
|---|---|
| Run | `eval/runs/20261202-1509_wrong_year_agent_pm1/` |
| Code | The commit that adds the ±1 year relaxation. Its `system_version.json` shows commit c68caa7 plus uncommitted changes, because the run was made just before that change was committed. |
| LLM | qwen3:4b (Q4_K_M) through Ollama, temperature 0, seed 42 |
| Search | Qdrant `sebun_bge768_hybrid_full` (1,104,538 points), bge-base-en-v1.5 + BM25, reranker bge-reranker-base, cutoff 0.7, 5 candidate slots |
| Machine | RTX 5060 Ti, Python 3.13 |

| Variant | Found |
|---|---|
| Correct year (control) | 10/10 |
| No year (control) | 9/10 |
| Year + 1 | 10/10 |
| Year − 1 | 9/10 |

The two misses are both Auto-Encoding Variational Bayes (y02). With no year, later VAE tutorials with the same phrase in their titles push it out of the 5 candidate slots. With 2012 (y02_minus1), the agent searched the open range "2012 onwards" rather than the single year, so the ±1 rule did not apply and the same tutorials came in.

## 1. Before running

Run everything from the project folder (the repo root).

1. Pull the latest `main`, and commit any local code changes. The run records the git commit and lists uncommitted files.
2. Check that Qdrant and Ollama are up:
   ```bash
   curl -s http://localhost:6333/collections      # must list sebun_bge768_hybrid_full
   curl -s http://localhost:11434/api/tags        # must list the OLLAMA_MODEL from .env
   ```
   If either fails, stop and ask the owner of the setup to start it. Don't start Docker or Ollama yourself.
3. Note what differs from the baseline: LLM model, Qdrant collection and its point count, GPU or CPU. The results page lists both setups side by side, so differences are visible, but say which ones were intended.

## 2. Running

```bash
python -X utf8 eval/run_author_keyword.py --questions eval_final/wrong_year_title_questions.json --name wrong_year_agent --tag <your_setup>
```

- `--tag` names the run folder, e.g. `--tag laptop_cpu` gives `eval/runs/<YYYYMMDD-HHMM>_wrong_year_agent_laptop_cpu/`.
- To run only some questions, list their ids: `... y02_correct y02_plus1`.
- A question takes about 10–60 s on a GPU, plus about 30 s to load the models.
- Don't change the questions or their answers to fit a result.

## 3. Analysis and comparison

```bash
python -X utf8 eval/analyze_wrong_year.py eval/runs/<run_id>
python -X utf8 eval/report_wrong_year.py eval/runs/<run_id> --baseline eval/runs/20261202-1509_wrong_year_agent_pm1
```

The first prints the tables. The second writes `eval/runs/<run_id>/wrong_year_results.html`, with:
- both setups side by side;
- found per variant, with the baseline and the change;
- a per-paper grid, marking each question that changed between found and missed;
- the missed papers and why, and every question with the agent's year filter.

Report:
- **Found per variant**, out of 10 each, and the total for the wrong-year variants out of 20. Always count against the full set; if only some questions ran, say so.
- **Changes from the baseline**, question by question.
- **For each miss**, where it was lost (the "Why" column): a year filter that left out the true year, an open range instead of a single year, the candidate slots, the cutoff or the LLM.
- **Route check:** every question should have taken the agent route, and none should have crashed.

### Baselines: qwen3:4b alone and Sonnet 5.5 + search

The same 40 messages go to two baselines, as for the author + keyword test:

```bash
python -X utf8 eval/run_llm_only.py --test 9
python -X utf8 eval/run_claude_agent.py messages --test 9
python -X utf8 eval/run_claude_agent.py record --test 9 --run-id <YYYYMMDD-HHMM>_claude_sonnet_web_t9     --index <n> --answer-file <answer.json> --seconds <wall time>
python -X utf8 eval/report_wrong_year.py eval/runs/20261202-1509_wrong_year_agent_pm1 --compare     --out eval_final/wrong_year_results_20261202.html
```

`--compare` adds the section “RAG vs qwen3:4b vs Sonnet 5.5 + search” (newest `*_llm_only_t9` and
`*_claude_sonnet_web_t9` run). A paper counts as found whatever year the baseline gave it.

## 4. Known limits

- **The LLM is not deterministic across machines.** Temperature 0 and a fixed seed make a run repeatable on one setup, but a different GPU, Ollama version or quantization can change the agent's searches. Rerun a changed question before calling it a regression.
- **The model can choose an open range.** The ±1 relaxation applies only when the agent searches a single year. If it sends only `year_from` or only `year_to`, the year is not relaxed (y02_minus1 in the baseline).
- **"Names the real year" is a text match.** It checks whether the true year appears in the answer, not whether the answer explains the mismatch correctly.

## 5. Results so far

| Run | Setup | Correct | No year | +1 | −1 |
|---|---|---|---|---|---|
| `20261202-1509_wrong_year_agent_pm1` (baseline) | qwen3:4b, RTX 5060 Ti | 10/10 | 9/10 | 10/10 | 9/10 |
| `20261202-1648_llm_only_t9` | qwen3:4b alone, no retrieval: correct id (correct title) | 0/10 (4/10) | 0/10 (8/10) | 0/10 (4/10) | 0/10 (2/10) |
| `20261202-1644_claude_sonnet_web_t9` | Sonnet 5.5 + arxiv.org search, correct id | 10/10 | 10/10 | 10/10 | 10/10 |
