# author_keyword_questions.json

Ground truth for questions that ask for papers by a named author on a keyword, typed the way a user would type them (e.g. "find me a paper by kingma about the ELBO"). There are 12 questions, two for each of the six authors in `arxiv_ground_truth_final.json`.

The queries are written as a real user would phrase them. They are not tuned to what the retrieval system handles well.

## Where the answers come from

- Source: the Qdrant collection `sebun_bge768_hybrid_full`. Every arXiv ID in the file exists there.
- For each question, the title and abstract of every paper by that author were searched for the keyword, and the matches were then checked by hand.
- An author's papers were found by surname plus first name or initial, ignoring accents. Other people with the same surname are excluded (e.g. Namrata Vaswani, Friso Kingma, William Radford).
- `year` is the year of the first arXiv version (v1), not the last update.

## File layout

```json
{
  "dataset": "arxiv-author-keyword-retrieval",
  "version": "1.1",
  "created": "2026-12-02",
  "comments": ["..."],
  "questions": [ { ... }, ... ]
}
```

Top-level `comments` is free text. Nothing in it is meant to be matched.

## Question fields

Every question has all of these keys.

| Key | Type | Meaning |
|---|---|---|
| `id` | string | Question ID, e.g. `"q3a"` |
| `parent_question` | string | The question in `arxiv_ground_truth_final.json` it belongs to, e.g. `"q3"` |
| `query` | string | The question as a user types it. Send this to the system. |
| `author` | string | The author's usual name |
| `author_variants` | list of strings | Spellings of the name as they appear on arXiv |
| `keywords` | list of strings | Short terms for the topic, e.g. `["ELBO", "evidence lower bound"]` |
| `expected_ids` | list of strings | Every correct arXiv ID |
| `best_ids` | list of strings | The IDs from `expected_ids` that answer the query most directly. Equal to `expected_ids` when there is only one answer. |
| `expected_papers` | list of objects | One object per ID in `expected_ids`: `arxiv_id` (string), `title` (string), `year` (int), `primary_category` (string), `is_best` (bool) |
| `comment` | string or `null` | Notes for people reading the file. Never use it for matching. |

## Running the test

[`eval/run_author_keyword.py`](../eval/run_author_keyword.py) sends the questions to the app's agent route and scores the results. Run it from the project folder, with Qdrant and Ollama up:

```bash
python -X utf8 eval/run_author_keyword.py                # all 12 questions
python -X utf8 eval/run_author_keyword.py q3a q2b q6a    # chosen questions only
```

Each run writes a new folder, `eval/runs/<YYYYMMDD-HHMM>_author_keyword_agent/`. `python -X utf8 eval/analyze_author_keyword.py eval/runs/<run_id>` prints the result tables for a run. [author_keyword_agent_protocol.md](author_keyword_agent_protocol.md) explains the checks to do before a run, the fields of each record, how to report results, and the known limits.

## Scoring

Only `expected_ids` and `best_ids` are needed:

```python
import json

data = json.load(open("author_keyword_questions.json", encoding="utf-8"))
for q in data["questions"]:
    retrieved = run_system(q["query"])               # list of arXiv IDs
    hits = set(retrieved) & set(q["expected_ids"])
    best_hits = set(retrieved) & set(q["best_ids"])
```

A useful pair of measures:
- **Any correct:** at least one `expected_ids` paper retrieved.
- **Best found:** at least one `best_ids` paper retrieved.

Match on the arXiv ID without a version suffix: `1312.6114`, not `1312.6114v3`.

## Things to know

- **Author lists are cut at 20 authors.** Qdrant stores only the first 20 authors of a paper. If the author comes after position 20, an author filter can't find that paper. For this reason GPT-3 (2005.14165) is not used in these questions.
- **Titles can change between arXiv versions.** The titles here are the ones in the database. For example, 1804.07745 is listed as "Loss in Translation: Learning Bilingual Word Mapping with a Retrieval Criterion"; its first-version title was "Improving Supervised Bilingual Mapping of Word Embeddings".
- **Which papers count as best is a judgement call.** The `comment` on q2a, q2b, q3a and q6a explains the choice where it isn't obvious.
