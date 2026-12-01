// Follow-up chips for a crowded result (threeofus_main.CROWDED_MIN), in two places:
//   - Search (search=): inside the summary message ("Topic · Filters: none"), above the papers (app.send_summary);
//   - Explore (no key): its own small message between the agent's answer and its paper cards (app.send_narrow).
// `props` = {topic, kept, pool, mode?}: the search topic (Explore: the user's question), how many papers passed
// the reranker cutoff, and mode "explore" for Explore answers.
// Every chip only puts a message in Chainlit's box: nothing is sent, so the user sees it, can change it, and
// presses Enter. Search adds the year= / author= keys; Explore adds a plain sentence (the agent reads words, and
// its year filter needs a year or time in the user's words: DATE_HINT_RE). The chosen chip stays marked.
import { useState } from "react";
import { CalendarRange, UserRound, Pencil, ListFilter, CornerDownLeft } from "lucide-react";

const CHIPS = [
  { label: "Since 2024", key: "year=2024-", say: "Only papers from 2024 onward.", icon: CalendarRange },
  { label: "2020 – 2023", key: "year=2020-2023", say: "Only papers from 2020 to 2023.", icon: CalendarRange },
  { label: "Before 2020", key: "year=-2019", say: "Only papers from before 2020.", icon: CalendarRange },
  { label: "Other years", key: "year=", say: "Only papers from ", icon: Pencil },
  { label: "An author", key: "author=", say: "Only papers by ", icon: UserRound },
];

// Put text in Chainlit's message box (a React-controlled textarea) with the cursor at the end.
function fillComposer(text) {
  const box = document.getElementById("chat-input");
  if (!box) return;
  const setter = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, "value").set;
  setter.call(box, text);
  box.dispatchEvent(new Event("input", { bubbles: true }));
  box.focus();
  box.setSelectionRange(text.length, text.length);
}

export default function Narrow() {
  const [picked, setPicked] = useState(null);
  const explore = props.mode === "explore";

  const pick = (chip) => {
    setPicked(chip.label);
    if (explore) {
      const q = props.topic.trim();
      fillComposer(`${q}${/[.?!]$/.test(q) ? "" : "."} ${chip.say}`);
    } else {
      fillComposer(`search= ${props.topic} ${chip.key}`);
    }
  };

  return (
    <div className="narrow" role="group" aria-label="Narrow your results">
      <p className="narrow-q">
        <ListFilter className="narrow-head-icon" />
        <span>
          <b>{props.kept} of {props.pool} papers</b>{" "}
          {explore ? "matched this question about equally well, so the cited papers came from a crowded field."
                   : "match about equally well."}{" "}
          Narrow by year or author:
        </span>
      </p>
      <div className="narrow-chips">
        {CHIPS.map((c) => {
          const Icon = c.icon;
          return (
            <button key={c.label} type="button" aria-pressed={picked === c.label}
                    className={"narrow-chip" + (picked === c.label ? " is-picked" : "")} onClick={() => pick(c)}>
              <Icon className="narrow-icon" />
              {c.label}
            </button>
          );
        })}
      </div>
      {picked && (
        <p className="narrow-hint">
          <CornerDownLeft className="narrow-icon" />
          Added to the message box: check it, then press Enter to {explore ? "ask again" : "search"}.
        </p>
      )}
    </div>
  );
}
