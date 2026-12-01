"""Chainlit GUI helpers (paper cards, select buttons, reading-list sidebar, zip export, chat resume).

No handlers are registered here: threeofus_main.py owns the @cl.on_* / @cl.action_callback
decorators (and the auto-login + data layer) and calls these functions.
The sidebar needs public/elements/ReadingList.jsx; saved chats live in history.db (db.py).
"""

import asyncio
import json

import chainlit as cl

import export

MAX_HISTORY_TURNS = 10  # question/answer pairs kept for follow-up questions
MAX_SHOWN_PAPERS = 100  # papers kept in papers_by_id (session is saved to the DB, capped at 1 MB)

WELCOME = """Hi! Ask me about arXiv papers.

Ask in your own words, and the assistant searches the papers:
- A research question: *How are GNNs used for drug discovery?*
- An author: *What has Iryna Gurevych published on fact checking?*
- After a search: *List all authors of 1 and 2*

Commands for faster response:
- **search=** {a general topic} \\[optional filters for year and author\\]
  - *search= graph auto-encoders year=2016- author=Kipf; Welling*
- **title=** *attention is all you need*

Click **☐ Add to reading list** under a paper to save it."""


# ---------------------------------------------------------------- session state
# Current reading list (papers bearing a checkmark, in user order).
def reading_list() -> list[dict]:
    return cl.user_session.get("reading_list", [])


# Paper dict shown earlier in this chat, by arXiv id.
def paper_by_id(arxiv_id: str) -> dict | None:
    return cl.user_session.get("papers_by_id", {}).get(arxiv_id)


# Reset the GUI state for a new chat.
def init_session() -> None:
    cl.user_session.set("reading_list", [])
    cl.user_session.set("papers_by_id", {})   # every paper shown so far
    cl.user_session.set("buttons", {})        # arxiv_id -> (select Action, message id)
    cl.user_session.set("history", [])        # conversation memory for follow-ups
    cl.user_session.set("sidebar_pinned", True)   # reading-list panel pinned by default
    cl.user_session.set("last_results", [])   # [[label, arxiv_id], ...] of the latest result (numbered from 1)


# After a resume, add any session keys that were not restored (keeps restored ones).
def ensure_session() -> None:
    for key, empty in (("reading_list", []), ("papers_by_id", {}), ("history", []), ("last_results", [])):
        if not isinstance(cl.user_session.get(key), type(empty)):
            cl.user_session.set(key, empty)
    cl.user_session.set("buttons", {})        # Action objects are never restored


# Save the session (shown papers, last results, reading list, mode, history) to the chat in history.db now.
# Chainlit itself only saves it when the browser disconnects normally, so a server restart, crash or reload
# would otherwise lose everything since then (e.g. the agent then sees no shown papers). Called after each message
# and each reading-list change.
async def save_session() -> None:
    from chainlit.data import get_data_layer
    session = cl.context.session
    data_layer = get_data_layer()
    if not data_layer or not getattr(session, "thread_id", None) or not getattr(session, "has_first_interaction", False):
        return
    try:
        await data_layer.update_thread(thread_id=session.thread_id, metadata=session.to_persistable())
    except Exception as exc:   # never break the chat over a save; the disconnect save still runs
        print(f"[session] could not save chat {session.thread_id}: {type(exc).__name__}: {exc}", flush=True)


# ---------------------------------------------------------------- mode (banner) and last results
# Tell the page a message started ("search", "title", "ask") or a chat started/reopened (None). The page no
# longer shows the mode: it moves the message box border to its next colour per message (public/custom.js,
# section 6) and resets it to grey for None.
async def show_mode(mode: str | None) -> None:
    await cl.send_window_message({"type": "mode", "mode": mode})


# "Long chat" banner above the message box (public/custom.js section 13): shown while the chat's history is at or
# above its limit, hidden otherwise (and on a new chat).
async def show_history_banner(tokens: int, limit: int, show: bool) -> None:
    await cl.send_window_message({"type": "history_size", "tokens": tokens, "limit": limit, "show": show})


# Remember the labels of a result just shown (replaces the previous one) and its best match (the LLM's top
# pick, or the title lookup's paper), so the agent can read the labels.
def set_last_results(labelled_hits: list[tuple[str, object]], best_label: str | None = None) -> None:
    cl.user_session.set("last_results", [[label, hit.arxiv_id] for label, hit in labelled_hits])
    cl.user_session.set("last_best", best_label)


# Papers of the last result in display order, each a paper dict with its label in that result; the best
# match has "best": True.
def last_result_papers() -> list[dict]:
    best = cl.user_session.get("last_best")
    papers = []
    for label, arxiv_id in cl.user_session.get("last_results") or []:
        paper = paper_by_id(arxiv_id)
        if paper is not None:
            papers.append({**paper, "label": label, "best": label == best})
    return papers


# Papers the agent is told about for this message: the latest result only. Every result is numbered from 1,
# so a number ("compare 2 and 3") always means a paper of the latest result; older papers are reached by title.
def papers_for_message(prompt: str) -> list[dict]:
    return last_result_papers()


# ---------------------------------------------------------------- conversation memory
# Conversation so far as [{"role", "content", "tags"}]; tags (set by code, see threeofus_main.memory_tags)
# decide whether a turn is read in a later turn (threeofus_main.select_history strips them for LangChain).
def history() -> list[dict]:
    return cl.user_session.get("history", [])


# Append one entry to the session history, keeping the last MAX_HISTORY_TURNS pairs.
def remember(role: str, content: str, tags: dict | None = None) -> None:
    items = history()
    items.append({"role": role, "content": content, "tags": tags or {}})
    cl.user_session.set("history", items[-2 * MAX_HISTORY_TURNS:])


# ---------------------------------------------------------------- result display (data -> GUI)
# These only reshape search results for display; they take plain values, so app.py never imports
# threeofus_main (which would load a second copy of the module under Chainlit).

# Publication year from a hit's metadata; 0 if missing.
def paper_year(hit) -> int:
    year = (getattr(hit, "metadata", None) or {}).get("year")
    return year if isinstance(year, int) else 0


# Hits picked by the model, in display order, with their labels ("3", "S2"); r is a SearchResponse. The label
# is the paper's position in this result (every result is numbered from 1).
def picked_hits(r) -> list[tuple[str, object]]:
    # labels follow the order on screen (1, 2, 3 ... then S1, S2 ...), on every route, so "compare 2 and 1"
    # means the 2nd and 1st cards shown (not the papers' positions in the reranker's candidate list)
    papers = [(str(i), r.papers[n - 1]) for i, n in enumerate(r.top_papers, start=1)]
    surveys = [(f"S{i}", r.surveys[n - 1]) for i, n in enumerate(r.top_surveys, start=1)]
    return papers + surveys


# Label of the best match as shown on its card; None if there is no best match.
def best_label(r) -> str | None:
    if not r.best:
        return None
    return next((label for label, hit in picked_hits(r) if hit is r.best[1]), None)


# 'Last, First[, Suffix]' -> 'First Last[ Suffix]' (BibTeX export needs the last name last).
def display_author(name: str) -> str:
    parts = [p.strip() for p in name.split(",")]
    return " ".join([parts[1], parts[0]] + parts[2:]) if len(parts) > 1 and parts[1] else parts[0]


# Convert a retrieved hit into the paper dict used by the GUI and the zip export.
def to_paper(hit, label: str, why: str = "") -> dict:
    meta = hit.metadata
    authors = meta.get("authors") or []
    if isinstance(authors, str):
        authors = authors.split("; ")
    categories = meta.get("categories") or [meta.get("primary_category") or "cs"]
    if isinstance(categories, str):
        categories = categories.split()
    abstract = hit.text.split("\n\n", 1)[-1]
    return {
        "chunk_id": hit.point_id, "label": label, "arxiv_id": hit.arxiv_id, "title": hit.title,
        "authors": [display_author(a) for a in authors], "year": paper_year(hit), "categories": categories,
        "abstract": abstract, "abstract_snippet": abstract[:300] + ("..." if len(abstract) > 300 else ""),
        "why_relevant": why, "score": round(hit.vector_score, 4),
        "abs_url": hit.url, "pdf_url": f"https://arxiv.org/pdf/{hit.arxiv_id}",
        # compact copy of the chunk metadata, so a resumed chat can still write selected chunks
        "metadata": {k: meta[k] for k in ("year", "published", "primary_category", "categories",
                                          "authors", "doi", "journal_ref") if k in meta},
    }


# Rebuild a minimal hit from a saved paper dict (used after a chat is resumed from the DB).
def paper_to_hit(p: dict):
    from types import SimpleNamespace
    return SimpleNamespace(point_id=p["chunk_id"], arxiv_id=p["arxiv_id"], title=p["title"], url=p["abs_url"],
                           text=f"{p['title']}\n\n{p['abstract']}", vector_score=p.get("score", 0.0),
                           metadata=p.get("metadata") or {"year": p.get("year")})


# Markdown summary of a successful search response; filters_text comes from describe_filters().
def summary_md(r, filters_text: str) -> str:
    lines = []
    if r.search_prompt and r.search_prompt != r.prompt:
        lines.append(f"**Follow-up understood as:** {r.search_prompt}")
    label = "Title" if getattr(r, "mode", "search") == "title" else "Topic"
    lines.append(f"**{label}:** {r.analysis.corrected_query} · **Filters:** {filters_text}")
    if r.analysis.authors and getattr(r, "mode", "search") == "title":   # search: shown in the Filters line
        lines.append(f"**Author hint (bonus, not a filter):** {', '.join(r.analysis.authors)}")
    lines += [f"⚠️ {w}" for w in r.warnings]
    if r.criteria:
        lines.append("**Evaluation criteria:**\n" + "\n".join(f"- {c}" for c in r.criteria))
    if r.best:
        lines.append(f"**Best match:** {r.best[1].title}\n\n_{r.why_best}_")   # by title, no number
    if not picked_hits(r):
        lines.append("The model picked no papers from the results.")
    return "\n\n".join(lines)


# ---------------------------------------------------------------- widgets
# Buttons get a fixed id per message (not a random one): the browser appends every button it receives and
# removes only by id, so re-sending a message's button (chat resume after a reconnect/server restart) must
# first remove the copy the browser may still show; see resend().
def _button_id(kind: str, msg_id: str | None) -> str:
    import uuid
    return f"{kind}-{msg_id}" if msg_id else f"{kind}-{uuid.uuid4()}"


# Show a button under a message exactly once: drop a copy with the same id, then send it.
async def resend(action: cl.Action, for_id: str) -> None:
    await action.remove()
    await action.send(for_id=for_id)


# "Add to reading list" button for one paper; the label shows the checkmark state.
def select_button(arxiv_id: str, checked: bool, msg_id: str | None = None) -> cl.Action:
    return cl.Action(name="add_paper", payload={"arxiv_id": arxiv_id},
                     label="☑ Added to reading list" if checked else "☐ Add to reading list",
                     tooltip="Click to remove from reading list" if checked else "Click to add to reading list",
                     id=_button_id("select", msg_id))


# Original "Add to reading list" button (kept; select_button replaced it in the chat).
def add_button(arxiv_id: str) -> cl.Action:
    return cl.Action(name="add_paper", payload={"arxiv_id": arxiv_id},
                     label="Add to reading list", icon="plus")


# Button that opens the reading-list sidebar. Its id starts with 'open-list-' so the always-visible
# "Reading list" tab (public/custom.js) can find and click one of these buttons.
def open_list_button(msg_id: str | None = None) -> cl.Action:
    return cl.Action(name="open_list", payload={}, label="Reading list", icon="book-open",
                     id=_button_id("open-list", msg_id))


# Markdown card for one paper. The title ends with a chip naming the paper's number in this result ("Paper 2",
# "Survey S1": the number to use in follow-ups such as "compare 1 and 2"), drawn by public/theme.css from the
# inline code. Only the best match has a "why"; its link gets a marker ('#best', or '#match' for a title
# lookup, p["best_kind"] == "title") that theme.css turns into a "Best match" / "Title match" tag on the chip.
def paper_card(p: dict) -> str:
    authors = ", ".join(p["authors"][:3]) + (" et al." if len(p["authors"]) > 3 else "")
    why = f"_{p['why_relevant']}_\n\n" if p.get("why_relevant") else ""
    label = str(p["label"])
    chip = f"Survey {label}" if label.startswith("S") else f"Paper {label}"
    marker = ("#match" if p.get("best_kind") == "title" else "#best") if p.get("why_relevant") else ""
    url = p["abs_url"] + marker
    return (f"### [{p['title']}]({url}) `{chip}`\n"
            f"`{p['arxiv_id']}` · {p['year'] or 'year unknown'} · {authors}\n\n"
            f"{why}{p['abstract_snippet']}")


# True if the reading-list panel is pinned (default).
def is_pinned() -> bool:
    return cl.user_session.get("sidebar_pinned", True) is not False


# Save the pin state sent by the panel.
def set_pinned(pinned: bool) -> None:
    cl.user_session.set("sidebar_pinned", bool(pinned))


# Version of this chat's reading-list panel: "<chat id>-<n>", n counting the redraws in this chat. It must be
# unique across chats, not only within one: the browser tab keeps Chainlit's last sidebar key and the panel's
# stored copy (window.__readingListStore) when the user switches chats without a reload, and a plain counter
# that every chat starts at 1 made two chats share a version - the panel then did not open (key already seen)
# or could show the other chat's papers.
def sidebar_version(bump: bool = False) -> str:
    n = cl.user_session.get("sidebar_version", 0)
    if not isinstance(n, int):   # older chats may have saved something else
        n = 0
    if bump:
        n += 1
        cl.user_session.set("sidebar_version", n)
    chat = getattr(cl.context.session, "thread_id", None) or "chat"
    return f"{chat}-{n}"


# Redraw (and open) the right-hand panel with the current reading list.
# A new key/version each time: Chainlit ignores set_elements with an unchanged key, and the panel uses
# the version to decide whether to keep its own (browser-side) state or take the server's list.
async def refresh_sidebar() -> None:
    version = sidebar_version(bump=True)
    await cl.ElementSidebar.set_title("📚 Reading List")
    await cl.ElementSidebar.set_elements([
        cl.CustomElement(name="ReadingList",
                         props={"papers": reading_list(), "pinned": is_pinned(), "version": version}),
    ], key=f"reading-list-{version}")


# Send the current reading list to the page without redrawing the panel (no reload): an open panel updates
# its list in place (ReadingList.jsx); a closed one is opened by public/custom.js. It carries the panel's
# current version, so the stored copy it updates belongs to this chat's panel.
async def push_reading_list() -> None:
    import time
    await cl.send_window_message({"type": "reading_list", "papers": reading_list(), "pinned": is_pinned(),
                                  "version": sidebar_version(),
                                  "seq": time.time_ns()})   # seq: the panel confirms it applied this update


# Tell the page how many papers are in this chat's reading list (the badge on the top-bar "Reading list"
# button, public/custom.js section 3). Sent when a chat starts or is reopened; changes after that arrive with
# push_reading_list().
async def push_list_count() -> None:
    await cl.send_window_message({"type": "reading_list_count", "count": len(reading_list())})


# ---------------------------------------------------------------- start-up status panel
# The check that runs when a chat starts (threeofus_main.health_check) is shown as a small status panel
# (public/elements/Status.jsx): a live checklist while it runs, then one line ("Ready", "Ready with limits",
# "Setup failed") with the details folded away unless something needs the user's attention.
# data: {state: checking|ok|limited|failed, steps: [{key, label, state, detail, tech}], note, error, seq}
STATUS_STEPS = [("embed", "Embedding models"), ("index", "Paper index"), ("ranking", "Ranking model"),
                ("llm", "Language model")]


def new_status() -> dict:
    return {"state": "checking", "note": "", "error": "", "seq": 0,
            "steps": [{"key": k, "label": label, "state": "pending", "detail": "", "tech": ""}
                      for k, label in STATUS_STEPS]}


# Record one step's progress (called from the worker thread through health_check's step callback).
def set_status_step(data: dict, key: str, state: str, detail: str = "", tech: str = "") -> None:
    for s in data["steps"]:
        if s["key"] == key:
            s["state"] = state
            if detail or state != "running":   # a "running" report without text keeps the last detail
                s["detail"] = detail
            if tech:
                s["tech"] = tech
    data["seq"] += 1


# Final state: "failed" if the check raised (the step that was running is marked failed), "limited" if a
# step works with a limit, else "ok". The note (a loading line) is cleared.
def end_status(data: dict, error: str | None = None) -> None:
    if error:
        data["state"], data["error"] = "failed", error
        for s in data["steps"]:
            if s["state"] == "running":
                s["state"] = "fail"
    else:
        data["state"] = "limited" if any(s["state"] == "warn" for s in data["steps"]) else "ok"
    data["note"] = ""
    data["seq"] += 1


def status_element(data: dict, msg_id: str) -> cl.CustomElement:
    return cl.CustomElement(name="Status", props={**data, "panel_id": msg_id}, display="inline",
                            id=f"status-{msg_id}")


# Send the panel (in its "checking" state) as its own message; returns (message, element).
async def send_status(data: dict) -> tuple[cl.Message, cl.CustomElement]:
    msg = cl.Message(content="", metadata={"kind": "status"})
    element = status_element(data, msg.id)
    msg.elements = [element]
    await msg.send()
    await push_status(data, msg.id)
    return msg, element


# Live update: a window message the mounted panel takes in place (no element re-sent), as with diagnostics.
async def push_status(data: dict, panel_id: str) -> None:
    import copy
    await cl.send_window_message({"type": "startup_status", "panel_id": panel_id, "data": copy.deepcopy(data)})


# The finished state: pushed to the page, kept in the element, and saved in the message's metadata so a
# reopened chat redraws the same panel (resume()).
async def finish_status(msg: cl.Message, element: cl.CustomElement, data: dict) -> None:
    await push_status(data, msg.id)
    element.props = {**data, "panel_id": msg.id}
    await element.update()
    msg.metadata = {"kind": "status", "status": data}
    await msg.update()


# Close the right-hand panel.
async def close_sidebar() -> None:
    await cl.ElementSidebar.set_elements([])


# ---------------------------------------------------------------- messages
# Greeting shown when a chat starts; it carries a "Reading list" button, so the always-visible tab
# always has a button to trigger, even before the first search.
# The greeting is the Home screen (public/elements/Home.jsx); WELCOME is the plain-text version of it.
async def send_welcome() -> None:
    msg = cl.Message(content="", metadata={"kind": "welcome"})
    msg.actions = [open_list_button(msg.id)]
    msg.elements = [home_element(msg.id)]
    await msg.send()
    await push_list_count()


def home_element(msg_id: str) -> cl.CustomElement:
    return cl.CustomElement(name="Home", props={}, display="inline", id=f"home-{msg_id}")


# Follow-up question for a crowded search= result (threeofus_main.CROWDED_MIN): chips for years and an
# author (public/elements/Narrow.jsx). `crowded` = {"topic", "kept", "pool"}.
def narrow_element(crowded: dict, msg_id: str) -> cl.CustomElement:
    return cl.CustomElement(name="Narrow", props=crowded, display="inline", id=f"narrow-{msg_id}")


# Explore (agent) answers: the chips as their own small message between the answer and its paper cards.
async def send_narrow(crowded: dict) -> None:
    msg = cl.Message(content="", metadata={"kind": "narrow", "narrow": crowded})
    msg.elements = [narrow_element(crowded, msg.id)]
    await msg.send()


# Model summary message (Topic · Filters line, above the paper cards) with a "Reading list" button. A crowded
# result also gets the follow-up chips here, right under "Filters: none", so they are seen before the papers;
# `crowded` is kept in the metadata so a reopened chat can redraw them (resume).
async def send_summary(summary: str, crowded: dict | None = None) -> None:
    meta = {"kind": "summary", "narrow": crowded} if crowded else {"kind": "summary"}
    msg = cl.Message(summary, metadata=meta)
    if crowded:
        msg.elements = [narrow_element(crowded, msg.id)]
    msg.actions = [open_list_button(msg.id)]
    await msg.send()


# One paper card with its select button; remembers the paper and button.
async def send_paper(p: dict, checked: bool) -> None:
    shown = cl.user_session.get("papers_by_id")
    shown.pop(p["arxiv_id"], None)
    shown[p["arxiv_id"]] = p
    keep = {q["arxiv_id"] for q in reading_list()}
    for old_id in [i for i in shown if i not in keep][:-MAX_SHOWN_PAPERS]:   # drop oldest unselected
        del shown[old_id]
    msg = cl.Message(content=paper_card(p), metadata={"arxiv_id": p["arxiv_id"]})
    button = select_button(p["arxiv_id"], checked, msg.id)
    msg.actions = [button]
    await msg.send()
    cl.user_session.get("buttons")[p["arxiv_id"]] = (button, msg.id)


# Plain error/notice message.
async def send_notice(text: str) -> None:
    await cl.Message(text).send()


# Diagnostics panel element for a message; a fixed id per message so a resume never shows it twice.
DIAG_OPEN_KEY = "diagnostics_open"   # session key (and prefs key): the user's "Show diagnostics expanded" switch


# default_open = the user's settings switch: every panel (live, finished, reopened chat) starts that way.
def diagnostics_panel(data: dict, msg_id: str) -> cl.CustomElement:
    default_open = bool(cl.user_session.get(DIAG_OPEN_KEY, False))
    return cl.CustomElement(name="Diagnostics", props={**data, "panel_id": msg_id, "default_open": default_open},
                            display="inline", id=f"diag-{msg_id}")


# Collapsible diagnostics panel (public/elements/Diagnostics.jsx) shown under the answer. The data is also
# saved in the message's metadata (steps.metadata in history.db), so resume() can redraw it with the chat.
# `replaces` = id of the live panel this one takes over from: it opens if that one was open (Diagnostics.jsx).
async def send_diagnostics_panel(data: dict, replaces: str | None = None) -> None:
    msg = cl.Message(content="", author="diagnostics", metadata={"kind": "diagnostics", "diagnostics": data})
    msg.elements = [diagnostics_panel({**data, "replaces": replaces} if replaces else data, msg.id)]
    await msg.send()


# Live diagnostics panel, sent as soon as a message arrives: empty at first, then filled by
# watch_diagnostics() while the message is processed. It is not saved as diagnostics (kind 'diagnostics-live',
# no data): remove_live_diagnostics() takes it away when the answer is shown and the finished panel follows.
async def send_live_diagnostics() -> cl.Message:
    msg = cl.Message(content="", author="diagnostics", metadata={"kind": "diagnostics-live"})
    msg.elements = [diagnostics_panel({"mode": "search", "messages": [], "ranks": [], "live": True}, msg.id)]
    await msg.send()
    return msg


# While a message is processed (in a worker thread), send the diagnostics buffer to its live panel whenever
# it has changed. A window message, not an element update: the panel takes the data in place, without being
# re-created and without a file written per update. Runs until cancelled.
async def watch_diagnostics(diag, panel_id: str, every: float = 0.5) -> None:
    last = None
    while True:
        await asyncio.sleep(every)
        try:
            data = diag.to_dict()   # the worker may be adding to it right now: skip this round if that clashes
            key = json.dumps(data, sort_keys=True, default=str)
        except Exception:
            continue
        if key != last:
            last = key
            await cl.send_window_message({"type": "diagnostics_live", "panel_id": panel_id, "data": data})


# Take the live panel off the page (and out of the saved chat); never breaks the turn.
async def remove_live_diagnostics(msg: cl.Message) -> None:
    try:
        for element in msg.elements or []:
            await element.remove()
        await msg.remove()
    except Exception as exc:
        print(f"[diagnostics] could not remove the live panel: {type(exc).__name__}: {exc}", flush=True)


# Diagnostic digest as a plain-text message (kept; the GUI now uses send_diagnostics_panel).
async def send_diagnostics(lines: list[str]) -> None:
    if lines:
        await cl.Message("**Diagnostic digest**\n" + "\n".join(f"- {d}" for d in lines),
                         author="diagnostics").send()


# Swap a paper's select button so its label matches the checkmark state.
async def set_button_state(arxiv_id: str, checked: bool) -> None:
    buttons = cl.user_session.get("buttons")
    if arxiv_id not in buttons:
        return
    old, msg_id = buttons[arxiv_id]
    await old.remove()
    new = select_button(arxiv_id, checked, msg_id)
    await resend(new, msg_id)
    buttons[arxiv_id] = (new, msg_id)


# Rebuild buttons and the sidebar when an old chat is reopened (call ensure_session() first).
async def resume(thread: dict) -> None:
    selected = {p["arxiv_id"] for p in reading_list()}
    buttons = cl.user_session.get("buttons")
    steps = thread.get("steps", [])
    has_list_button = False
    # A message on screen to carry the hidden "Reading list" button when the chat has no result summary (e.g.
    # only research-mode answers): the Home screen if there is one, else the first message. Not steps[0]: that
    # is the on_chat_start run, which is never drawn, so a button there never reached the page and the
    # top-bar "Reading list" button had nothing to click.
    welcome_id, first_message_id = None, None
    for step in steps:
        meta = step.get("metadata") or {}
        if isinstance(meta, str):
            meta = json.loads(meta)
        if step.get("type") in ("assistant_message", "user_message") and first_message_id is None:
            first_message_id = step["id"]
        if meta.get("kind") == "welcome" and welcome_id is None:
            welcome_id = step["id"]
        if "arxiv_id" in meta and paper_by_id(meta["arxiv_id"]) is not None:
            button = select_button(meta["arxiv_id"], meta["arxiv_id"] in selected, step["id"])
            await resend(button, step["id"])   # never a 2nd copy if the browser still shows the old one
            buttons[meta["arxiv_id"]] = (button, step["id"])
        elif meta.get("kind") == "summary":
            await resend(open_list_button(step["id"]), step["id"])
            has_list_button = True
            if meta.get("narrow"):   # follow-up chips under the summary (same reason as diagnostics below)
                chips = narrow_element(meta["narrow"], step["id"])
                chips.for_id = step["id"]
                if not isinstance(thread.get("elements"), list):
                    thread["elements"] = []
                thread["elements"].append(chips.to_dict())
        elif meta.get("kind") == "welcome":   # redraw the Home screen (same reason as diagnostics below)
            home = home_element(step["id"])
            home.for_id = step["id"]
            if not isinstance(thread.get("elements"), list):
                thread["elements"] = []
            thread["elements"].append(home.to_dict())
        elif meta.get("kind") == "narrow" and meta.get("narrow"):   # chips under an Explore answer (send_narrow)
            chips = narrow_element(meta["narrow"], step["id"])
            chips.for_id = step["id"]
            if not isinstance(thread.get("elements"), list):
                thread["elements"] = []
            thread["elements"].append(chips.to_dict())
        elif meta.get("kind") == "status" and meta.get("status"):   # start-up status panel (same reason)
            panel = status_element(meta["status"], step["id"])
            panel.for_id = step["id"]
            if not isinstance(thread.get("elements"), list):
                thread["elements"] = []
            thread["elements"].append(panel.to_dict())
        elif meta.get("kind") == "diagnostics" and meta.get("diagnostics"):
            # Redraw the saved diagnostics panel under its own message. Chainlit sends `thread` to the browser
            # AFTER this resume and the browser then replaces all its elements with thread["elements"] (empty:
            # elements are not stored), so a panel sent separately would vanish. Adding it to that list keeps it.
            panel = diagnostics_panel(meta["diagnostics"], step["id"])
            panel.for_id = step["id"]
            if not isinstance(thread.get("elements"), list):
                thread["elements"] = []
            thread["elements"].append(panel.to_dict())
    carrier = welcome_id or first_message_id
    if not has_list_button and carrier:   # keep a button for the top-bar "Reading list" button to click
        await resend(open_list_button(carrier), carrier)
    if reading_list():
        await refresh_sidebar()
    await push_list_count()
    await show_mode(None)   # no remembered mode: the message box border is grey until the next message


# ---------------------------------------------------------------- reading list
# Add a shown paper to the reading list; returns False if already there (no toast: the card button shows it).
async def add_to_list(arxiv_id: str) -> bool:
    paper, items = paper_by_id(arxiv_id), reading_list()
    if paper is None or any(p["arxiv_id"] == arxiv_id for p in items):
        return False
    items.append(paper)
    cl.user_session.set("reading_list", items)
    return True


# Remove a paper from the reading list; returns False if it was not there.
async def remove_from_list(arxiv_id: str) -> bool:
    items = reading_list()
    kept = [p for p in items if p["arxiv_id"] != arxiv_id]
    cl.user_session.set("reading_list", kept)
    return len(kept) != len(items)


# Apply the order sent by the sidebar (list of arXiv ids); unknown ids are kept at the end.
def reorder(order: list[str]) -> None:
    by_id = {p["arxiv_id"]: p for p in reading_list()}
    new_order = [by_id[i] for i in order if i in by_id]
    new_order += [p for p in reading_list() if p["arxiv_id"] not in order]
    cl.user_session.set("reading_list", new_order)


# Build and send the zip (BibTeX + PDFs) for the reading list; returns False if empty.
async def export_list() -> bool:
    items = reading_list()
    if not items:
        await send_notice("Your reading list is empty: click **☐ Add to reading list** under a paper first.")
        return False

    status = cl.Message(f"Preparing {len(items)} papers. arXiv allows one download every "
                        f"3 seconds, so this takes about {3 * len(items)} s...")
    await status.send()

    # Show download progress in the status message.
    async def on_progress(i, n, p):
        status.content = f"Downloading PDF {i}/{n}: `{p['arxiv_id']}` {p['title'][:60]}"
        await status.update()

    try:
        data, failed = await export.build_zip(items, on_progress)
    except Exception as exc:
        status.content = f"❌ Export failed: {type(exc).__name__}: {exc}"
        await status.update()
        return False
    status.content = (f"✅ Done: {len(items)} papers. Click **reading_list.zip** below to download, "
                      "then import `reading_list.bib` into Zotero or Mendeley.")
    if failed:
        status.content += f"\n\n⚠️ These PDFs failed to download: {', '.join(failed)}"
    await status.update()
    # Message.update() does not send new elements, so attach the zip to the message explicitly
    zip_file = cl.File(name="reading_list.zip", content=data, display="inline", mime="application/zip")
    await zip_file.send(for_id=status.id)
    return True
