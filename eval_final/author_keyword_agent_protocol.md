# Protocol: testing the agent route with author + keyword questions

Instructions for an agent (e.g. Claude Code) or a person running this test. Follow the steps in order.

**What it tests.** Can the app find papers by a named author on a keyword when a user types a plain question, such as "find me a paper by kingma about the ELBO"? The message is sent with no `search=` or `title=` prefix, so the app takes the **agent route**: the LLM decides the searches, including the author filter.

**Files**

| File | Role |
|---|---|
| `eval_final/author_keyword_questions.json` | The questions and their answers (`expected_ids`, `best_ids`) |
| `eval_final/author_keyword_questions_README.md` | What each field means and how the answers were built |
| `eval/run_author_keyword.py` | Runner: sends the questions to the app and scores the results |
| `eval/analyze_author_keyword.py` | Analysis: prints the tables of §4 from a run folder. Needs no models or servers. |
| `eval/runs/<YYYYMMDD-HHMM>_author_keyword_agent/` | Output of one run |

**How the agent route decides what the LLM sees.** You need this to read the results.

1. **Search.** For each search the agent makes, Qdrant returns hits for the agent's query with the author filter applied, and the top 40 are reranked by `BAAI/bge-reranker-base`.
2. **Cutoff.** Papers with a rerank score below the cutoff are dropped. The default is 0.7 (`RERANK_CUTOFF`).
3. **N+2 slots.** At most N+2 of the remaining papers go to the LLM, with N = `MAX_PAPERS` (default 3, so 5 slots). N slots go to the reranker's best papers and 2 to Qdrant's own top 2 hits. So a paper can score well above the cutoff and still not be sent, if it ranks too low.
4. **LLM.** The LLM (`OLLAMA_MODEL`, e.g. qwen3:4b) reads the papers it was sent and cites the ones it chooses. The cited papers are the ones shown.

The code is in `threeofus_main.py`: see `AGENT_CANDIDATES`, `rerank_cutoff()` and `MAX_PAPERS`.

## 1. Before running

Run everything from the project folder (the repo root).

1. Pull the latest `main`.
2. Commit any local code changes. The run records the git commit, so uncommitted changes make it impossible to reproduce.
3. Check that Qdrant and Ollama are up:
   ```bash
   curl -s http://localhost:6333/collections      # must list sebun_bge768_hybrid_full
   curl -s http://localhost:11434/api/tags        # must list the OLLAMA_MODEL from .env
   ```
   If either fails, stop and ask the user to start it. Don't start Docker or Ollama yourself.
4. Use the system Python (there is no `.venv`).

## 2. Running

```bash
python -X utf8 eval/run_author_keyword.py                # all 12 questions
python -X utf8 eval/run_author_keyword.py q3a q2b q6a    # chosen questions only
```

- A question takes about 15–90 s on the local GPU, plus about 30 s to load the models at the start.
- Each question is a fresh chat: no history, no papers on screen, and the default reranker cutoff.
- Don't change the questions, `expected_ids` or `best_ids` to fit a result. If the ground truth looks wrong, report it to the user as a separate finding.

When the run finishes, print the analysis tables:

```bash
python -X utf8 eval/analyze_author_keyword.py eval/runs/<run_id>
```

This prints the tables for §4.1–4.4 and lists the papers to classify by hand for §4.5. Use these numbers rather than counting yourself. Your job is the reasoning: why each paper was lost, and whether each other paper shown is a false positive.

## 3. What a record holds

`records.jsonl` has one line per question. The fields used for scoring:

| Field | Meaning |
|---|---|
| `mode` | Route the app took. It should be `"agent"`; anything else is itself a finding. |
| `searches` | One entry per search the agent ran: `query`, `authors`, `year_from`, `year_to`, then `qdrant_ids` → `reranked_ids` → `sent_to_llm_ids` |
| `stages.llm_selected` | The papers the app showed, in order |
| `expected_rank` | For each expected paper, its 1-based rank at each stage (`qdrant`, `reranked`, `sent_to_llm`, `llm_selected`); `null` = absent |
| `shown_expected` / `shown_best` | Expected and best papers that were shown |
| `shown_other` | Shown papers that are not expected (possible false positives) |
| `answer`, `errors`, `warnings`, `latency_s` | The reply text, problems and time |

Ignore the inherited `target_id` and `target_rank` fields. They track only `best_ids[0]`.

## 4. Analysis and reporting

Always report two sets side by side:
- **All:** every paper in `expected_ids`.
- **Best:** the papers in `best_ids`, which is a subset of All.

A run can find most of All while missing a Best paper, or the other way round. Neither number is enough on its own.

### 4.1 Per question

| Question | All shown | Best shown | Other shown | Agent search (query; authors) | Time |
|---|---|---|---|---|---|
| q2b | 2/4 | 1/2 | 1802.05751 | `self-attention image recognition`; Ashish Vaswani | 85 s |

- **All shown** = `len(shown_expected)` / `len(expected_ids)`.
- **Best shown** = `len(shown_best)` / `len(best_ids)`.
- **Other shown** = the IDs in `shown_other`.
- **Agent search** = `query` and `authors` of each entry in `searches`.

### 4.2 Totals over the questions run

Compute each line twice, once for All and once for Best:

| Measure | How |
|---|---|
| Recall of shown papers | Sum of shown expected (or best) papers ÷ sum of expected (or best) papers |
| Questions with at least one hit | Questions where `shown_expected` (or `shown_best`) is not empty |
| Questions fully answered | Questions where every expected (or best) paper was shown |

Also report:
- **Precision of shown papers:** sum of `len(shown_expected)` ÷ sum of `len(stages.llm_selected)`.
- **Route check:** how many questions had `mode == "agent"`, how many had the correct author filter, and how many crashed or have `errors`.

Count against the full set. If only some questions were run, say e.g. "3 of 12 questions run", and don't present a partial run as the overall result.

### 4.3 How far the papers got, stage by stage

For All and for Best separately, count the expected papers present at each stage. Use `expected_rank[id][stage]` not being `null`.

| Stage | All | Best |
|---|---|---|
| `qdrant` (search hits) | | |
| `reranked` | | |
| `sent_to_llm` (at or above the cutoff) | | |
| `llm_selected` (shown) | | |

The drop between two rows shows which stage loses the papers.

### 4.4 Each missed paper

For every expected paper that wasn't shown, give its ID, whether it is a Best paper, and the stage where it was lost:

| Lost at | Condition | What to check |
|---|---|---|
| Search | Not in `qdrant` | The agent's `query` and `authors` filter. Was the keyword kept or rewritten? Was the author name right? |
| Reranker | In `qdrant`, ranked low in `reranked` | Its rank in `qdrant` compared with `reranked` |
| Cutoff | In `reranked`, not in `sent_to_llm`, score **below** the cutoff | How far below the cutoff its score was |
| N+2 slots | In `reranked`, not in `sent_to_llm`, score **at or above** the cutoff | Its rank in the search compared with N+2, and whether it was in Qdrant's top 2 |
| LLM | In `sent_to_llm`, not in `llm_selected` | The `answer` text. Was it left out, or mentioned without being cited? |

**Don't call a paper "below the cutoff" without checking its score.** A paper can be dropped with a high score because the N+2 slots were full.

Where to find the scores: in each entry of `searches`, `reranked_scores` lines up with `reranked_ids`. The cutoff is that entry's `cutoff`, or `rerank_cutoff` in `system_version.json` when `cutoff` is `null`. N+2 is `agent_candidates` in `system_version.json`. Runs from before 2026-12-02 don't record it; the default is 5.

### 4.5 Other papers shown

Look up the title of each `shown_other` paper in the record's `titles` field and classify it:
- **False positive:** off-topic for the query.
- **Possible ground-truth gap:** it fits the query, so it may belong in `expected_ids`. Report it to the user; don't edit the file yourself.

### 4.6 Hand-over

Name the run folder and the git commit (from `system_version.json`). Add one line to §6 below for each run. Don't commit anything unless the user asks.

### 4.7 Baselines: qwen3:4b alone and Sonnet 5.5 + search

The same 12 messages, word for word, go to two baselines (one message at a time, no history):

```bash
python -X utf8 eval/run_llm_only.py --test 8                          # qwen3:4b, no retrieval (Ollama must be up)
python -X utf8 eval/run_claude_agent.py messages --test 8              # list the messages for the Sonnet subagent
python -X utf8 eval/run_claude_agent.py record --test 8 --run-id <YYYYMMDD-HHMM>_claude_sonnet_web_t8     --index <n> --answer-file <answer.json> --seconds <wall time>
python -X utf8 eval/compare_baselines_new_tests.py                     # section in author_keyword_results_20261202.html
```

The Sonnet runs use the Claude Code subagent `arxiv-web-searcher` (web search and fetch on arxiv.org only), one fresh
subagent per message. A baseline finds a paper when it writes its arXiv id (**correct ID**, the like-for-like measure)
or, for qwen3:4b, its id or title (**correct title**). Every other id it wrote is looked up in Qdrant (needs Qdrant up;
`--no-qdrant` skips it). The section goes between `<!-- baselines:start -->` and `<!-- baselines:end -->`, so rerunning
replaces it. Sonnet ran through Claude Code, not the API: its settings can't be fixed and web results change over time.

## 5. Known limits

- **20-author cap.** Qdrant stores only the first 20 authors of each paper, so an author filter can't find a paper where the author is listed after position 20 (e.g. Radford on GPT-3, 2005.14165). The questions avoid such papers; any new questions must too.
- **The LLM is not deterministic.** Two runs of the same question can differ. Before reporting a change between runs, rerun the question.
- **Keyword versus wording.** Expected papers were chosen from title and abstract text, and some never use the exact keyword. For example, 1312.6114 and 2107.00630 say "variational lower bound", not "ELBO". A miss on those is not automatically a system error.

## 6. Results so far

| Run | Questions | Result |
|---|---|---|
| `20261202-1035_author_keyword_agent` (commit e727dcb, qwen3:4b) | q3a, q2b, q6a (3 of 12) | q6a: 3/3 expected shown. q3a: 1/3 expected; 1/1 best. q2b: 2/4 expected; 1/2 best, plus one other (1802.05751). |
| `20261202-1050_author_keyword_agent_qdrant_server_all12` (commit a0b99d8, qwen3:4b) | all 12 | 14/22 expected and 11/16 best shown. Precision 14/14. q1b and q4b showed nothing: the right papers were Qdrant's and the reranker's top 2, but scored below the 0.7 cutoff. |
| `20261202-1644_llm_only_t8` (qwen3:4b alone, no retrieval) | all 12 | Correct id: 1/22 expected, 0/16 best, 1/12 questions. Correct title: 2/22. 8 papers named, 6 of them with an id of another paper or not in our corpus. |
| `20261202-1644_claude_sonnet_web_t8` (Sonnet 5.5 + arxiv.org search) | all 12 | Correct id: 17/22 expected, 15/16 best, 12/12 questions. 22 papers named, 17 expected; the other 5 are real papers that are not expected (e.g. q6b capsule point-cloud papers without Hinton). |

From that run:
- **Totals (3 questions):** 6/10 of all expected papers shown and 4/5 of best papers. Precision 6/7.
- **q3a:** 1312.6114 and 2107.00630 ranked 10th and 11th after reranking, with scores near 0, well below the 0.7 cutoff. Neither abstract says "ELBO".
- **q2b:** HaloNets (2103.12731), a best answer, scored 0.838, above the cutoff. It was dropped because it ranked 6th after reranking and only 5 slots were available; it was 5th in Qdrant, so it didn't get one of Qdrant's two slots either. Attention Augmented Conv (1904.09925) was the reranker's top result and was sent to the LLM, which left it out. Image Transformer (1802.05751) was shown though it isn't expected; it's about image generation, not recognition, so it's a false positive.
