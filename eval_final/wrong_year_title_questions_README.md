# wrong_year_title_questions.json

Ground truth for questions that ask for a paper by its exact title and a year, where the year is often wrong. The author is never mentioned. It tests whether a wrong year stops the system from finding a paper it would otherwise find, for example because the agent turns the year into a hard filter.

There are 40 questions: 10 papers, each asked 4 times. The wording is the same every time; only the year changes.

## The papers

| Group | arXiv | Title | v1 year | Title type |
|---|---|---|---|---|
| y01 | 1309.4168 | Exploiting Similarities among Languages for Machine Translation | 2013 | specific |
| y02 | 1312.6114 | Auto-Encoding Variational Bayes | 2013 | generic |
| y03 | 1406.5298 | Semi-Supervised Learning with Deep Generative Models | 2014 | generic |
| y04 | 1412.2306 | Deep Visual-Semantic Alignments for Generating Image Descriptions | 2014 | specific |
| y05 | 1511.07571 | DenseCap: Fully Convolutional Localization Networks for Dense Captioning | 2015 | specific |
| y06 | 1607.04606 | Enriching Word Vectors with Subword Information | 2016 | specific |
| y07 | 1803.02155 | Self-Attention with Relative Position Representations | 2018 | medium |
| y08 | 1906.05909 | Stand-Alone Self-Attention in Vision Models | 2019 | specific |
| y09 | 2102.12092 | Zero-Shot Text-to-Image Generation | 2021 | generic |
| y10 | 2212.04356 | Robust Speech Recognition via Large-Scale Weak Supervision | 2022 | specific |

Titles, years and categories were read from the Qdrant collection `sebun_bge768_hybrid_full`. `true_year` is the year of the first arXiv version (v1).

## The four variants of each paper

| `variant` | Year given | Role |
|---|---|---|
| `correct` | The true year | Control: shows the question works when the year is right |
| `no_year` | None | Control: shows whether giving a year helps or hurts |
| `plus1` | True year + 1 | The common real mistake, e.g. the conference year (AEVB: ICLR 2014) |
| `minus1` | True year − 1 | The same mistake in the other direction |

The query is always `find me the paper "<title>" from <year>`, or without `from <year>` for `no_year`. Every given year is inside the database's range (1990–2026).

Compare each test variant with the `correct` control of the same `paper_group`. If the control fails too, the miss is not caused by the year.

## Title type

`title_type` describes how many other papers look like the title. It was measured by searching the exact title with no filters (hybrid top 40, then the app's reranker) and counting the other papers scoring at or above 0.7:

- `specific`: 1–5 other papers; the paper ranks 1st, or 2nd for y06.
- `medium`: about 12 (y07).
- `generic`: 18–32 (y02, y03, y09). With a wrong year, these are likely to return a look-alike paper rather than nothing.

y02 (AEVB) is the extreme case. With no year it ranks 23rd after reranking, behind later VAE tutorials that use the same phrase in their titles. With a 2013 or 2012–2014 filter it ranks 1st and nothing else scores above 0.24.

## File layout

```json
{
  "dataset": "arxiv-title-wrong-year-retrieval",
  "version": "1.0",
  "created": "2026-12-02",
  "comments": ["..."],
  "questions": [ { ... }, ... ]
}
```

Top-level `comments` is free text. Nothing in it is meant to be matched.

## Question fields

| Key | Type | Meaning |
|---|---|---|
| `id` | string | e.g. `"y02_plus1"` |
| `paper_group` | string | The paper the question is about, e.g. `"y02"`. All four variants of a paper share it. |
| `variant` | string | `correct`, `no_year`, `plus1` or `minus1` |
| `is_control` | bool | True for `correct` and `no_year` |
| `query` | string | The question as sent to the system |
| `title` | string | The exact title used in the query |
| `true_year` | int | Year of arXiv v1 |
| `given_year` | int or `null` | The year in the query; `null` for `no_year` |
| `year_offset` | int or `null` | `given_year − true_year` |
| `title_type` | string | `specific`, `medium` or `generic` (see above) |
| `expected_ids` | list of strings | The one correct arXiv ID |
| `best_ids` | list of strings | Same as `expected_ids`. Kept so the format matches `author_keyword_questions.json`. |
| `expected_papers` | list of objects | `arxiv_id`, `title`, `year`, `primary_category` |
| `comment` | string or `null` | Notes for people reading the file. Never use it for matching. |

## Running the test

```bash
python -X utf8 eval/run_author_keyword.py --questions eval_final/wrong_year_title_questions.json --name wrong_year_agent --tag <your_setup>
python -X utf8 eval/report_wrong_year.py eval/runs/<run_id> --baseline eval/runs/20261202-1509_wrong_year_agent_pm1
```

[wrong_year_title_protocol.md](wrong_year_title_protocol.md) has the full steps, the baseline numbers and how to report a comparison. The baseline results are in [wrong_year_results_20261202.html](wrong_year_results_20261202.html).

## Scoring

Match on the arXiv ID without a version suffix. Useful measures:

- **Found:** the expected paper was shown, per variant (e.g. 10/10 `correct`, x/10 `plus1`).
- **Drop from control:** papers found in `correct` but missed in a test variant of the same group.
- **Wrong paper shown:** a different paper was shown instead, most likely for `generic` titles.

Also worth recording from the agent route: whether the agent set `year_from`/`year_to`, to what values, and whether the reply pointed out that the year was wrong.
