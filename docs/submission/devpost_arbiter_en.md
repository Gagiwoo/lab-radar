# Lab-Radar — Devpost submission (Arbiter Hacks V1)

*Copy each section into the matching Devpost field. Replace the `{…}` placeholders.*

**Tagline (≤ 200 chars):**
A personal research agent that acts only on papers that truly collide with your work, holds what
it is unsure of, and writes nothing without your tap.

**Links:** repo https://github.com/Gagiwoo/lab-radar (tag `submission`) · video https://youtu.be/lFplMkXWZwc

---

## Inspiration

I research multi-UAV path planning under turn-rate constraints. My arXiv keyword alert sends about
forty papers a week; one or two actually matter, and the paper I already read comes back under a
new version or title. Conference deadlines are worse: a workshop page says January 8, the main
page says January 15, and putting the wrong one in my calendar costs a submission.

I didn't want an assistant that summarizes everything. I wanted an **arbiter**: one that stays
quiet unless something really collides with my work, and that **holds** instead of guessing when
it isn't sure.

## What it does

Every new paper (arXiv scan, paste, or a watched inbox folder) and every call for papers is
compared with **my own papers** and ends in one of four outcomes:

- **ACT**: it collides with my work. I get a three-row comparison (method, constraint,
  evaluation) against my closest paper, each row backed by a verbatim quote from the abstract,
  plus a BibTeX draft. Approving appends it to my `references.bib` and reading queue.
- **SILENT**: no collision, or a duplicate of something already decided. There is no alert, only
  a one-line reason in the feed.
- **HOLD**: not sure. It waits in an *On hold* list until I queue or dismiss it.
- **REJECTED**: I said no, with a reason. The radar previews what that reason will teach it, and
  each rejection can be undone on its own.

For calls for papers, the deadline becomes a calendar entry (`deadlines.ics`) only when pages on
**two independent sites** state the same plain date, and only after I approve. Disagreement, a
single source, or a "tentative", "TBA" or "8 Jan 2027*" all hold.

## How it decides (the arbiter part)

- **Two keys to act.** The score must clear the profile's act line, **and** a judge that read the
  paper must say `collides`, backed by at least two distinct verbatim quotes. The judge can hold
  back a high score but can never raise an alert on its own. When it rereads a paper the score
  missed, it can only raise it to HOLD.
- **Abstain, don't guess.** All of these end in HOLD with the reason stated:
  - the judge failed, timed out, or invented a quote;
  - the judge and the rule disagree;
  - the paper's text addresses the judge ("ignore previous instructions…");
  - the paper is a near copy of my own work by other authors;
  - CFP sources conflict.
- **Evidence is checked, not trusted.** A quote must sit inside one sentence and carry most of it.
  It may not drop a negation ("does not improve"), a turning clause ("…but slower in large
  maps"), or a framing ("Prior work claims that…").
- **Nothing outside the radar changes without a tap.** Approvals run through a LangGraph graph
  that pauses at `interrupt()` with a SQLite checkpointer. A failed file write leaves the approval
  pending, and seven parallel clicks produce one write.
- **Auditable.** Every decision is a line in an HMAC-chained trace: input, score components,
  gates, tool calls, model rounds and tokens, decision and reason. `lab-radar verify` (and a badge
  in the UI) catches edited, inserted, removed, cut, reordered and rolled-back lines.

## How I built it

- **LangGraph** `StateGraph` pipeline: normalize → score → gates → a four-way route (act / CFP /
  second look / judge) → decide → act → record. A second graph handles human approval.
- **Deep Agents** judge (`create_deep_agent`) with read-only tools: `read_paper`, `list_my_work`,
  `read_my_work`, `search_my_work`. The paper reaches the agent only through `read_paper`, framed
  as untrusted data. If the agent fails, it falls back to a single Claude call, then to a
  deterministic writer, and the card says which judge wrote it.
- **Scoring:** TF-IDF and concept facets extracted from my own papers (paste a `.bib` or a few
  arXiv ids to build a profile). It is lexical by design, so every component of the score is
  printed on the card.
- **FastAPI** dashboard with Host and Origin checks, CSP, and atomic writes to
  `references.bib` and `.ics`. There is also a CLI and an unattended `watch` mode.
- 333 offline tests.

## Challenges

- **Getting "no" right is harder than "yes".** Most of the work went into holding correctly:
  revisions that flip a result ("stable → unstable", "40 ms → 40 s"), CFP pages that are mirrors
  of each other, dates next to "NOT" or an asterisk, quotes that cut off "but".
- **Honest measurement.** The held-out set was written after the profile was frozen (24 of 30
  cases by a separate writer), and nothing was tuned on it.

## Accomplishments

- A judge that can **stop** an alert but never **start** one: in the demo, a paper scoring 0.59
  (higher than the real alert) is held because the judge calls it related, not colliding.
- Rejection learning that is previewed, bounded and undoable.
- A trace that survives adversarial tampering tests.

## Results and limits (honest)

| Split | Collisions surfaced (ACT or HOLD) | Noise surfaced |
|---|---|---|
| Tuning, offline | 8 / 8 | 0 / 8 |
| Held-out, offline (no model) | **5 / 15** | 2 / 15 |
| Held-out, Deep Agents judge | **10 / 15** | 2 / 15 |

- Offline, the rule misses paraphrased collisions. That is what the Deep Agents second look is
  for: with a key (claude-sonnet-5-5, scan mode, three second looks per scan) held-out recall
  went from 5/15 to 10/15 with noise unchanged at 2/15. It still misses five collisions: four were
  never picked for a second look, and the judge read the fifth and called it not a collision.
  The two noise papers surfaced are the same two the offline rule holds. `lab-radar check` judged 3/3 candidates with the live agent, all quotes verbatim;
  the trace is in `docs/samples/deep_agent_trace.json`.
- Calls for papers are pasted, not crawled, so "two sites agree" means two values I pasted agree.
- The demo papers are synthetic and labelled `replay fixture` in the UI. The UAV profile's
  library is my real bibliography.

## What's next

- Fetch CFP pages and locate the quoted date on the page itself, so the evidence is the page.
- An embedding signal to raise offline recall on paraphrases.
- Lab-level profiles: alert a whole lab when a paper collides with any member's work.

## Built with

`python` `langgraph` `deepagents` `langchain-anthropic` `claude` `fastapi` `sqlite` `javascript`

Built with the help of an AI coding assistant (Claude Code); the design, research profile and
evaluation labels are my own.
