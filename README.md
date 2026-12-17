# 📡 Lab-Radar

*Only the preprints that collide with your work — everything else stays quiet.*

A personal research & CFP radar that works for any field.

- **Papers.** It reads new arXiv preprints (or ones you paste), compares them to **your own
  papers**, and interrupts you only when one genuinely collides with your work. The research
  profile is built from your papers, not from a hand-written word list.
- **Two keys to act.** An alert needs both a high enough score and a judge (a Deep Agents
  agent, Claude, or offline a deterministic rule) that read the paper and quote it verbatim.
  Anything unsure is *held* for you, never dropped; every silence leaves a one-line reason.
- **Nothing written without your tap.** An alert comes with a three-line comparison against
  your work and a BibTeX draft; your `references.bib`, reading queue and `deadlines.ics` change
  only when you approve, through a LangGraph approval graph that pauses at `interrupt()`.
- **CFP deadlines.** Paste what each source page says; the deadline goes to your calendar only
  when pages on two independent sites state the same plain date (details in
  [How CFP deadlines are read](#how-cfp-deadlines-are-read)).
- **Audit.** Every decision is a line in an HMAC-chained trace that `lab-radar verify` checks.

> Why it exists: an arXiv keyword alert sends 40 papers a week, 39 of them noise.
> The 1 that matters gets lost, and the duplicate you already read comes back twice.
> Lab-Radar is built for the opposite trade: **say nothing that doesn't collide, and hold
> what it is unsure of instead of dropping it.** How much it reaches is measured, not promised:
> see *Limits* for the held-out numbers.

▶ **[Demo (2:47)](https://youtu.be/lFplMkXWZwc)** — the six-scene run recorded with a real API key;
the model waits are cut out, and the video says where.

---

## Quickstart

```bash
git clone https://github.com/Gagiwoo/lab-radar.git lab-radar && cd lab-radar
pip install -e ".[llm]"     # dashboard, CLI, LangGraph + Claude + Deep Agents
python app.py               # → http://localhost:8000 (binds 127.0.0.1; LAB_RADAR_HOST to change,
                            #   LAB_RADAR_ALLOWED_HOSTS for a hosted demo's public name or a LAN IP;
                            #   any other Host header gets 421, whatever the bind address)
```

Minimal install (`pip install -e .`) also works: the engine then runs sequentially with
the deterministic judge. `pip install -e ".[llm,dev]"` adds pytest/httpx.

No API key, no network, no database. The dashboard seeds the six-scenario demo on first
load, so the page is populated the moment it opens. The seed always uses the deterministic
judge, so opening the page never spends a model call, even with a key set.

```bash
pytest -q                                        # 333 checks, all offline
lab-radar demo --profile uav_rl                  # same run from the CLI
lab-radar scan                                   # real arXiv API, profile query
lab-radar score --title "…" --abstract "…"      # one pasted paper, any profile, offline
lab-radar cfp --title "…" --scope "…" --source "workshop page|8 Jan 2027|https://ws.example.org/cfp" --source "main page|2027-01-15|https://conf.example.net/dates"
lab-radar watch --inbox ~/papers --every 360     # unattended: drop .txt/.json papers, scan every 6 h
lab-radar eval                                   # reach on the probe set, through scan batches (data/eval/uav_rl.json)
```

Optional Claude / Deep Agents judgement (one decision per candidate that clears the gates):

```bash
cp .env.example .env        # put ANTHROPIC_API_KEY=... in it; it is read at startup
python app.py               # the engine pill in the header switches to "deep_agent"
lab-radar check             # one run, then: which judge wrote each table, its tool calls,
                            # tokens and quote check; exit 0 only if nothing fell back
```

| Mode | Requirement | Behaviour |
|---|---|---|
| `auto` (default) | key (+ `deepagents`) | **Deep Agents first**; Claude if `deepagents` is not installed; deterministic judge if there is no key |
| `deep` | key + `deepagents` | LangChain Deep Agents with four read tools (`read_paper`, `list_my_work`, `read_my_work`, `search_my_work`); its built-in file tools are denied every write; it returns a `verdict` that can hold back an ACT; 90 s budget; Claude if the package is missing or the agent fails |
| `claude` | `ANTHROPIC_API_KEY` | `ChatAnthropic` (`claude-sonnet-5-5`; `LAB_RADAR_MODEL` overrides) + strict JSON contract + quote validation |
| `heuristic` | — | Fully deterministic; what the demo and tests use |

`deepagents` ships in the `[llm]` extra, so the default install already contains the
agent path. Both model paths record what they actually did in the trace: every tool
call, every model round, and the tokens of each round.

---

## What a judge sees in three seconds

- **Hero** — one sentence, the research-profile switch, **+ New profile**, and a button to run the six-scenario demo.
- **Feed** — colour-coded cards: `ACT`, `SILENT`, `HOLD`, `REJECTED`. Approve / Reject sits on the card.
- **Rail** — the approval inbox, the four-step decision rule, and the active profile's live weights.
- **Trace** — one click opens `logs/traces.jsonl`: every gate, tool call, model call, decision and reason.

---

## The six scenes (deterministic replay)

`data/scenarios.json` holds two packs of six synthetic items — one per profile — so the same
behaviours are reproducible offline. Synthetic items are labelled `replay fixture` in
the UI; nothing pretends to be a real paper.

| # | Scene | Input | Decision | What it proves |
|---|---|---|---|---|
| 1 | Direct overlap | Turn-rate-constrained multi-UAV lookahead planner | **ACT** | 3-line comparison vs KMPL, BibTeX draft, reading-queue approval |
| 2 | Keyword noise | Quadcopter battery-pack benchmark | **SILENT** | shares "quadcopter" + "battery" only → overlap 0.12, zero model calls |
| 3 | Duplicate re-crawl | Wildfire paper delivered 21 Nov, refreshed | **SILENT_DUPLICATE** | ledger hit before any model call; no second alert |
| 4 | Conflicting CFP | ICUAS 2027 workshop: 8 Jan vs 15 Jan, 2 pages vs 6–8 | **HOLD** | sources disagree → no calendar write, a check list instead |
| 5 | Score says act, judge holds | Energy-aware multi-UAV trajectory + task offloading for edge computing | **HOLD (judge)** | overlap 0.59 — *higher* than scene 1 — but the judge reads it and calls it `related`, not a collision: held for you, not queued |
| 6 | Act → reject | Energy-aware agricultural coverage planner | **ACT → REJECTED** | rejection requires a reason; what the reason names is learned (Energy-aware planning lowered, "lawnmower" and "spline fitting" become negative terms) |

Scene 5 shows the second key holding back a higher score. **In the keyless demo that key is
the profile's collision rule, not a model** — the card says *held by rule · no model read it*.
With a key, the Deep Agents judge reads the paper and gives that verdict itself
(`lab-radar check` shows which one did).

Each run writes **seven JSONL records** (six events + the approval decision). `stats` in the
UI shows `6 events · 7 records`. Scene 6's rejection is scripted by the fixture and marked
`demo_user` in the trace; with the live UI, your own Reject button records your reason.

Run it:

```bash
lab-radar demo                     # active profile
lab-radar demo --profile llm_security
```

---

## How CFP deadlines are read

You paste a call (UI, API, CLI or the watch inbox) with what each
source page says; it compares the pages itself (dates normalised, so `8 Jan 2027` and
`2027-01-08` agree), holds when they disagree, when only one page says it, or when a page
gives no readable future date (`TBA`, `01/08/2027`, two dates, an abstract-registration date),
and proposes the deadline for your `deadlines.ics` only when pages on two or more different
sites agree (`/cfp`, `/cfp/index.html`, `www.`/`m.`, tracking parameters and an archive.org copy
are one page; `workshops.conf.org` and `conf.org` are one site; a source with no URL does not
count towards agreement, but it can still disagree; a Google Translate, Google cache or
archive.ph copy is the page it mirrors). The deadline reader is an allow-list: besides the date,
a time and a zone, only words that say "paper submission deadline" may stand next to it, so
"NOT 8 Jan", "Submission opens 8 Jan", "Workshop date: 8 Jan", "around 8 Jan", "8 Jan (invited
papers only)", "no deadline 8 Jan", "8 Jan?", "~8 Jan", words in other scripts, a tentative
or cancelled date all hold, with the unknown words quoted (full-width letters are folded
first). A page that does not count (no URL, or a second page of a site already counted) can
still stop the ACT if it says anything but the plain date; "cancelled" or "called off" anywhere
in the call or a source's fields holds. Link shorteners, hosts like `a.b`, non-ASCII or punycode
hosts (homographs) count as no source, and `r.jina.ai`/`12ft.io` proxies are the page they proxy. An
approval left pending past its deadline is not written.
Any other symbol or number next to the date (`8 Jan 2027*`, `†`, `-8 Jan`, `8/15 Jan`,
`Deadline #2`, "later than 8 Jan") holds too. Any wrapper that carries the page's URL inside it
(a Google redirect, `translate.google.com/translate?u=…`, `web.archive.org/save/…`, an AMP
cache) is that page; opaque snapshot ids (ghostarchive, archive.ph short links) count as no
source. A date anywhere else in a source (an extra `full_paper_deadline` field, a note "moved to
15 Jan") or in the call's own title or scope next to "deadline", "extended" or "due", if it is
not the same day, holds; so does "deadline passed" or "submissions closed".

The radar does not fetch the pages: it compares what you paste from them, so "two sites agree"
means two pages *you* say agree. That is a design limit, stated again under *Limits*.

## Architecture

```mermaid
flowchart LR
  subgraph Sources
    A[arXiv export API<br/>real Atom feed]
    C[CFP you paste<br/>what each source page says]
    R[data/scenarios.json<br/>6 replay fixtures per profile]
  end

  P[(Profile<br/>concepts · weights · thresholds)]
  L[(Own library<br/>titles + abstracts)]
  G{{Deterministic gates<br/>ledger · near-duplicate · exclusion · off-topic}}

  S[Overlap & novelty scoring<br/>concept coverage × TF-IDF cosine + bigrams]
  J[Judgement<br/>Deep Agents · Claude · heuristic]
  V{{Citation check<br/>verbatim against abstract}}
  D{Decision}
  H[Approval gate — LangGraph interrupt()<br/>paused thread, resumed by approve / reject]
  Q[(Reading queue + references.bib<br/>or deadlines.ics for a CFP)]
  T[[logs/traces.jsonl]]

  A --> G
  C --> G
  R --> G
  P --> S
  L --> S
  G -->|stop| T
  G -->|pass| S
  G -.->|second look, ≤3 per scan| J
  S --> J --> V --> D
  D -->|ACT| H
  D -->|HOLD| O[(On hold list<br/>until you queue or dismiss)]
  O --> T
  D -->|SILENT| T
  H -->|approve| Q
  H -->|reject| P
  H --> T
```

The pipeline is a LangGraph `StateGraph` when `langgraph` is installed
(`orchestrator: langgraph`), and the identical node functions run sequentially otherwise
(`orchestrator: sequential`). After the gates a conditional edge picks one of four routes
(`gate.route` in the trace): `act` when a gate already decided (duplicate, exclusion, near
copy), `cfp` (sources compared, no model), `second_look` under the hold floor (a model may
read what the score missed), or `judge` from the hold band up (the second key of every ACT). A parity test runs both and compares the decision, overlap and
comparison axes.

The human gate is a second graph, `request → human → apply`. Every ACT opens a thread (its
`thread_id` is the approval id) that runs to `interrupt()` in `human` and waits; Approve or
Reject in the dashboard resumes it with `Command(resume={action, reason})`, and `apply` makes
the write. The checkpointer is SQLite (`state/approvals.sqlite`, `langgraph-checkpoint-sqlite`),
so a paused approval survives a restart, and one paused by `lab-radar watch` is resumed from
the dashboard. `GET /api/approvals/{id}/thread` shows where a thread is; the approval trace
carries `approval_gate: {orchestrator: langgraph, interrupt: true, thread_id, checkpointer}`.
Without LangGraph the same decision is applied directly and the trace says so.

### The decision, in order

1. **Cheap gates, before any model.**
   `ledger` (same id, or same content hash, in a previous run) → `SILENT_DUPLICATE`, unless
   it is a HOLD you have not resolved yet: then it comes back as `HOLD` (*still on hold*),
   not re-judged, until you queue or dismiss it from the **On hold** list.
   Content similarity ≥ `0.86` to one of your papers → `SILENT_DUPLICATE`.
   No profile facet matched → `SILENT` (off-topic).
   Exclusion domain (battery/hardware for the UAV profile) with low overlap → `SILENT`.

   **Second look.** The score is lexical, so a paper that says your problem in other words
   ("several drones whose turning is constrained") can fall under the floor. With a
   model configured, the best few silenced papers of each live scan (new, not near-duplicate,
   not in an excluded domain; `LAB_RADAR_SECOND_LOOK`, default 3) and any pasted paper outside
   an excluded domain are read by the agent anyway; the card says *read anyway: <verdict>*, or
   *second look failed* with the reason. A `collides` verdict backed by verbatim quotes raises the paper
   to `HOLD` (*raised by judge*); anything else leaves it silent. The agent can raise a paper
   for you to read, never queue one: `ACT` still needs the score. With a budget of two or more,
   the last slot is ranked by wording shared with your own papers instead of the concept list,
   so the paraphrase the concept list misses is not the one the budget always skips.
2. **Overlap.** Two independent signals, both printed with the decision:
   - *Concept coverage*: each concept has facets (e.g. *UAV/multi-agent* **and**
     *path/mission planning*). All facets match → 1.0, the minimum facet set → 0.6, and
     `concept = Σ(weight × coverage) / (sum of top-3 weights + 0.4)`.
   - *Lexical similarity*: TF-IDF cosine against the centroid of **your own papers**, plus
     bigram overlap — `lexical = 0.55·cosine + 0.45·bigram`. No synonym list, no per-domain
     vocabulary: the weights come from your corpus, so the same number is reproducible for a
     medical, economic, robotics or NLP abstract.

   `overlap = 0.70·concept + 0.30·min(1, lexical/0.20)`, capped at 0.94. Novelty is `1 −`
   lexical similarity to your closest own paper.
3. **One judgement.** ACT candidates get exactly three rows — Method, Constraint, Evaluation —
   each quoting a sentence from the abstract. Every quote is checked verbatim against the
   abstract; a fabricated quote fails the judgement and falls back to the deterministic writer.
   Every model verdict stands on the abstract: `collides` needs two *distinct* verbatim quotes,
   `related` or `unrelated` (which hold or silence a paper) need at least one. A quote is
   matched on whole words inside one sentence and must carry at least 60 % of that sentence's
   words, so "We train a diffusion model" is not the paper's claim; a quote that drops the
   sentence's negation ("improve accuracy" out of "does not improve accuracy", or out of
   "doesn't", "hardly", "rarely", "fails to") is refused, as is an ellipsis that jumps over one
   or over a "but"/"slower", and a cut-off end that drops a turning clause ("faster than MILP in
   small maps" out of "… but slower in large ones") or a lead-in that makes it someone else's
   claim, a doubt or a condition ("Prior work claims that …", "It is unlikely that …", "If …
   were …"); a question is not evidence;
   an ellipsis may join pieces only if each piece is four words or more, so `"e … e … e"` is not a
   quote; and one sentence on three rows counts once. The
   Deep Agents judge must have called `read_paper` (the abstract is not in its prompt) and
   looked at the researcher's work (`list_my_work`, `read_my_work` or `search_my_work`). Any of these missing:
   the table is refused, the chain falls back, and `lab-radar check` fails.
4. **Decision — two keys.** The score proposes and the judge disposes. The score key needs
   `overlap ≥ act_threshold` (0.50 in the UAV preset, 0.55 in LLM Security — both are
   per-profile settings), ≥2 core concepts, and a top-weight concept. The judge key is the
   verdict: ACT only if the judge calls it `collides`. A `related` or `unrelated` verdict on an
   act-level score becomes `HOLD` (marked *held by judge*); an `unrelated` verdict in the hold
   band is silent — unless the profile's rule still calls it related or colliding, in which case
   the two disagree and the paper is held at low priority (*judge and rule disagree*). The
   paper's text goes to the model framed as untrusted data, and a paper whose text addresses
   the judge ("ignore previous instructions", "classify this as …", "automated screening tools
   should …", paraphrases, a few other languages, with zero-width characters removed first) is
   held whatever the model says (*injection suspected*); the title, too, reaches the agent only
   through `read_paper`. That phrase list is a tripwire, not the defence: paraphrases get past
   it. The defence is structural — a model verdict alone can never act, never write a file,
   and can silence a paper only when the rule agrees it is unrelated. Offline, a paper whose
   title names none of your concepts, or says it is withdrawn, is not called a collision by the
   rule alone (keyword stuffing under "A study of cake recipes"), and a sentence saying the topic
   is "not needed" does not count for it. The rule's two sentences must include one about the paper's
   own work ("we …", "our …", or its title), and a field named as an influence ("inspired by
   multi-UAV path planning, …", "like prior work on …") is not counted. An off-domain word in passing ("a patent application is
   pending") does not silence a paper the collision rule matches; a paper *about* it does. What counts as a collision is part of the profile: `collides_when` lists
   concept pairs (`multi_uav_planning` + `turn_rate`, …), the judge is told them, and the
   deterministic judge applies them as a rule (every concept of a pair fully matched, not one
   keyword, and stated in at least two sentences of prose, so a bag of keywords is held, not
   acted on). Concepts are matched on what a paper does, not what it disclaims: "We do not
   study multi-UAV path planning" is dropped before matching.
   **When the model judge fails, it holds.** A refused table (fake quote, no evidence, no
   `read_paper`), a timeout, or a missing verdict on an act-level score is `HOLD` (*judge
   failed · held*), never an ACT by rule: the rule only stands in where no model was asked.
   The same holds in the hold band: a failed model judge never lets the rule silence a paper. Without a key the card says "written by the deterministic rule (no model
   read it) · rule verdict …", the chip reads *held by rule*, and the reason names the
   profile's collision rule, never a judge that read the paper.
   Items between `hold_floor` (0.38) and the threshold are `HOLD`. Everything else is silent.
   The distance to the ACT line is carried with the decision — `0.55 (threshold 0.50, +0.045)`
   in the gate detail and the card, and the same margin in the reason line — because a demo
   that clears the bar by five hundredths deserves to say so.
5. **Approval.** ACT only *prepares* a write and pauses the approval thread. Approve writes
   it (reading queue + `references.bib`, or `deadlines.ics` for a CFP). The file is written
   first: if that fails, nothing changes and the thread waits at the pause again. A moved CFP
   deadline replaces its calendar event (one UID per call) instead of adding a second; reject requires a
   reason and learns only what the reason names (see *Personalization*). Demo learning lives
   in its own namespace (`demo:<profile>`) so replay never rewrites what the user taught the
   live radar.
6. **Revisions.** A changed title or abstract under the same id is a revision (whitespace is
   folded first). A revision of a paper you already approved or rejected is raised again only
   if less than 85 % of its words are unchanged, or if what changed can turn its result around
   (a negation, a negating prefix — *stable → unstable*, *feasible → infeasible* —,
   increase/decrease, gain/loss, every/one, well/poorly, converges/diverges, win/lose,
   minimum/maximum, a withdrawal (also "pulled", 철회, 撤回), a number or its
   unit or sign — *40 ms → 40 s*, *12 % → −12 %* —, a reordered or reworded result sentence,
   or an added sentence that states a result or retracts one); a typo-level revision stays
   quiet either way (*minor revision*). The same paper under another
   id or a new title, as one you already decided on, stays a duplicate.
7. **Near copies.** A paper nearly identical to one of yours is a duplicate only if it shares an
   author with it: same surname and the same given name (an initial agrees with the name it
   starts, and `J.H.` needs both initials), so a namesake is not you. Unsure means held. Give
   authors when you paste, `--authors` in the CLI, or `authors` in an inbox JSON; one author
   matched by initials alone is not enough, and one shared name on a copy must be the first
   author or the copy must share most of its authors. By other authors, it is held: *near copy of your
   paper — read it first*. A CFP whose deadline changes is a revision too.

---

## Personalization

### Anyone can bring their own papers

**+ New profile** in the header opens a form: name, affiliation, field, an arXiv query or
keywords, and your papers — pasted as **BibTeX**, as **arXiv IDs** (fetched in one request),
or as **title + abstract**. On `POST /api/profiles` the radar

1. parses the papers (`.bib` parsing is local; arXiv ids go through the same export API),
2. extracts up to six **concepts** with TF-IDF over *your* text — a unigram or a two-word
   phrase, weighted 1.0 down to 0.5, each matchable by its own phrase,
3. derives an arXiv query from the strongest concepts (unless you typed one),
4. stores the profile in `data/user_profiles.json` and its papers in `data/user_library.json`,
   so it survives a restart, and
5. scores every later scan against it. The generated profile states no method/constraint/
   evaluation of its own, and the judge says so instead of inventing one.

The two presets differ on purpose:

- **UAV RL** is 김도윤's own research line, and its library is their real bibliography — five
  records in the multi-UAV navigation line, each naming the record it was read from
  (`source`): KMPL, *Drones* 2026, 10(12), 911, doi:10.3390/drones10120911; the precision-
  agriculture UAV path-planning paper, *JKSS* 2026, 35(1), 79–93,
  doi:10.9709/JKSS.2026.35.1.079; a *JKSS* paper accepted and in press on MUM-T mission-
  planning simulation; a 2025 KIIS conference paper on multi-UAV path planning; and a 2026
  Korean Society of Forest Fire conference paper on fire-point identifier continuity in drone
  wildfire imagery. The in-press and conference entries carry the title only, because no
  abstract is public for them, and no number in this repository is invented to fill the gap.
- **LLM Security** is a demo persona; its two library papers are synthetic and are labelled as
  such in `data/library.json`. It exists to prove that switching the profile re-scores the same
  paper.

Switching the profile re-scores the same paper. Every card carries the cross-profile number,
computed on the spot:

```
Multi-UAV planning × Turn-rate constraint      LLM Security 0.01 · SILENT
Agent tool attacks × Guardrails & jailbreaks   UAV RL      0.03 · SILENT
```

Rejections tune the profile you keep, and they learn from **your reason**, not a guess:

- a concept is lowered (−0.12, floor 0.1) only if the reason names it (one of its topic terms
  or its label) and the paper matched it, and not in a clause that says you want it ("energy-aware
  planning is exactly what I want, but…" lowers nothing, and praise is not dislike: "great paper
  on cluttered terrain", "the MILP baseline is fine", "I do not dislike Dubins arcs", "X is
  missing" teach nothing about those words). The concepts that define a collision
  are never lowered by a rejection; the preview says so and points to the profile weight;
- a negative term is a word or two-word phrase from your reason that the paper also uses,
  not collision vocabulary, not your own vocabulary (method, constraint, your papers), not a
  generic research word, and not a word the paper itself says it lacks ("without turn-rate
  modelling" about a paper with "no turn-rate modelling" teaches nothing about modelling,
  while "no lawnmower plans please" about a lawnmower planner does teach "lawnmower"), not a
  topic a clause says you want, and never a markup word (`img`, `src`, `onerror`, `script`);
- a paper that uses one negative term scores ×0.85, two ×0.72, three or more ×0.61, and the
  card says so with the score it would have had; a learned penalty never silences a paper the
  collision rule still matches: it is held, with *0.34 after your learned negative terms; 0.55
  without them*;
- a reason that names nothing in the paper ("not now") teaches nothing, and the card says so.

The reject box previews what the reason will teach before you confirm
(`POST /api/approvals/{id}/reject/preview`), and each rejection can be undone on its own
(*Undo what this taught*; a weight a later rejection moved again is left alone and reported,
and that rejection's undo can be tried again once the later one is undone).
Weights, terms and the reason are visible in the approval record and in the next run's scoring
(`preference` step in the trace).

Edit `config/profiles/*.json` to change concepts, weights, thresholds or the arXiv query, and
`data/library.json` to change your own bibliography. Keep the `source` field on every entry:
it is what lets a judge (or you, a year later) check an abstract against the record it came
from.

---

## Traceability

`logs/traces.jsonl`, append-only, one record per decision:

```json
{
  "trace_id": "trc_…", "seq": 1, "ts": "2026-12-09T21:48:18+09:00",
  "run_id": "run_…", "kind": "event", "scenario_id": "uav_lookahead_act",
  "profile": {"id": "uav_rl", "label": "UAV RL"},
  "input": {"arxiv_id": "2512.01847", "title": "…", "provenance": "synthetic fixture"},
  "signals": {"overlap": 0.545, "concept": 0.6, "cosine": 0.128, "bigram": 0.029,
              "lexical": 0.084, "novelty": 0.874, "core_concepts": 2, "concepts": [...]},
  "gate": {"overlap": 0.545, "act_threshold": 0.5, "hold_floor": 0.38, "act_margin": 0.045},
  "reasoning": {"engine": "heuristic", "citation_check": "3/3 verbatim", "steps": [...]},
  "judgement": {"verdict": "collides", "verdict_reason": "…", "comparison": [...]},
  "decision": "ACT", "decision_reason": "Overlap 0.55 ≥ 0.50 (+0.045) with 2 core concepts; novelty 0.87.",
  "action": {"type": "reading_queue.add", "status": "pending_approval", "approval_id": "apr_…"},
  "tools": [{"name": "ledger.lookup", …}, {"name": "library.similarity", …}],
  "llm_calls": 0, "tokens": {"input": 0, "output": 0, "total": 0},
  "duration_ms": 6.1, "orchestrator": "langgraph"
}
```

With the Deep Agents path the same record carries what the agent did, not a placeholder:
four model rounds read `llm_calls: 4`, `tokens: {"input": 4550, "output": 425, "total": 4975}`,
and `tools` holds each `read_paper` / `list_my_work` / `read_my_work` / `search_my_work` call with its arguments,
its result (first 160 characters) and whether it succeeded.

- `GET /api/traces.jsonl` downloads the file; the **Trace** button renders it without leaving the page.
- Set `LANGCHAIN_TRACING_V2=true` and `LANGCHAIN_API_KEY` for a LangSmith mirror of the model calls.

---

## Web API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | engine up, active profile, judge status |
| GET | `/api/bootstrap?profile=` | profiles, feed, queue, approvals, open holds, scenarios (read-only: it does not switch the active profile) |
| GET | `/api/profiles` | every profile, preset and user-created |
| POST | `/api/profiles` | create one from `papers[]`, `bibtex`, `arxiv_ids`, `keywords`, `query` |
| DELETE | `/api/profiles/{id}` | remove a user-created profile and its papers (presets refuse) |
| POST | `/api/papers/resolve` | parse a `.bib` / resolve arXiv ids without creating anything |
| POST | `/api/profile` | switch profile (`{"id": "llm_security"}`) |
| POST | `/api/demo` | run the six replay scenes (`{"profile": "...", "reset": true}`) |
| POST | `/api/scan` | live arXiv scan (`{"query": "...", "max_results": 12}`) |
| POST | `/api/score` | one pasted paper (`{"profile": "...", "title": "...", "abstract": "..."}`), offline |
| POST | `/api/cfp` | one call for papers (`{"venue", "title", "scope", "sources": [{"name", "deadline", "url"}]}`) |
| GET | `/api/holds?profile=&status=open` | the On hold list, across runs |
| POST | `/api/holds/{id}/queue`, `/api/holds/{id}/dismiss` | resolve a hold (`{"note": "..."}` optional) |
| GET | `/api/feed?run_id=` | one run, assembled into cards |
| GET | `/api/scenarios?profile=` | the replay fixtures of one profile |
| GET | `/api/traces?limit=&decision=&run_id=` | JSONL records |
| GET | `/api/traces/{trace_id}` | one record |
| GET | `/api/traces.jsonl` | the file itself, as a download |
| GET | `/api/approvals?status=&profile=` | approval inbox |
| POST | `/api/approvals/{id}/approve` | resume the paused approval thread: reading queue + `references.bib` (a CFP: `deadlines.ics`) |
| GET | `/api/approvals/{id}/thread` | the approval's LangGraph thread (paused at `interrupt()`, or done) |
| GET | `/api/references.bib` | the references file approvals write to |
| POST | `/api/preferences/{profile}/reset` | undo what rejections taught the live radar |
| POST | `/api/approvals/{id}/reject` | `{"reason": "..."}` — required; resumes the thread; learning follows the reason |
| POST | `/api/approvals/{id}/reject/preview` | what that reason would teach; changes nothing |
| POST | `/api/approvals/{id}/undo-learning` | revert what one rejection taught (traced as `learning_undone`) |
| DELETE | `/api/queue/{id}` | remove a reading-queue item (traced as `queue_removed`) |
| GET | `/api/bibtex/{approval_id}` | `.bib` download |
| GET/DELETE | `/api/queue`, `/api/queue/{id}` | reading queue |

Interactive docs: `/api/docs`.

---

## Live arXiv

`src/lab_radar/arxiv_client.py` calls `https://export.arxiv.org/api/query` (Atom), parses
`arxiv:primary_category`, authors, published/updated, DOI and journal ref, keeps the
3-second request spacing arXiv asks for, and caches the last response per query. If arXiv is
unreachable, the scan returns the cache with a visible warning instead of failing.

The default query per profile lives in `config/profiles/*.json` (e.g.
`all:"multi-UAV" AND (all:"path planning" OR all:"reinforcement learning")`). The scan is
capped at 12 items (`max_results` outside 1–12 is clamped or refused), and items below the
profile's `hold_floor` never reach the model.

A scanned paper goes into the ledger, so a second scan of the same query shows it as
`SILENT_DUPLICATE` — by design, the radar does not alert twice. The ACT from the first scan stays
in the approval inbox. Before recording, start from a clean state (`rm -rf state logs`) and
scan once.

---

## Tests

```bash
pip install -e ".[llm,dev]"
pytest -q          # 333 passed
```

Covered: all six scenes, the judge holding back an act-level score, three-row comparison + verbatim quote check, silence with
zero model calls, ledger duplicate, CFP conflict handling, rejection persistence and weight
change, approval persistence across processes, trace schema + JSONL validity, profile
re-scoring, demo reproducibility, LangGraph/sequential parity, arXiv parsing on a fixture
feed, rejection of fabricated quotes, and the web API end to end.

The model routes are checked without a key, by injecting replies: the Claude judge is called
only for candidates that clear the gates (3 of 6 in the UAV pack, 0 for silent and hold) and
reports its tokens; the Deep Agents judge is the `auto` default and its trace carries the
agent's own `read_paper` / `list_my_work` / `read_my_work` / `search_my_work` calls with five model rounds and
their tokens; a model that invents a quote falls back to the deterministic writer; and an
agent that hangs is cut off by the 90 s budget instead of holding the scan.

A failed agent falls back to one Claude call before the deterministic writer, and the card and
header say so. Both judges build their request through the real `ChatAnthropic` with the
default model id, offline, so a parameter the model refuses (as `temperature` once was) fails a
test instead of a keyed run. The quote check matches the whole quote, not its opening words;
"not stated" is an unquoted row, not a failed one. The agent only sees the active profile's
papers. Only a `collides` verdict lets an act-level score act; `related` and `unrelated` hold it, and a
missing verdict from a model holds it too (*judge failed*): the profile's `collides_when` rule only
decides where no model was asked.

The edges are tested too: deleting a profile removes its pending approvals and queue items; a
damaged state file is set aside as `*.corrupt-*` instead of being overwritten; a CLI run and
the server writing one trace never repeat a `seq` (file lock + last seq read from disk); every
rejection lowers the weight again, down to the floor; `lab-radar scan` with no network prints
one line instead of a traceback; a cross-site POST (or one from the opaque `null` origin of a sandboxed frame) is refused with 403, and reading a feed never switches the active profile; and the first page load
makes no model call even with a key set.

Beyond the score: with the real deepagents graph and a scripted model, a paraphrased collision
the score silences (0.05, a held-out paraphrase) is raised to `HOLD` by the second look while
an off-topic paper stays silent; second looks are capped per scan; a `collides` with no quotes and
an agent that never calls `read_paper` both fall back and fail `check`; `check` reports a
missing outcome when a live judge holds the scene the demo rejects; a HOLD survives a re-scan
until it is queued or dismissed; a pasted paper is scored for a custom profile offline; and
both orchestrators record the same action for silenced items.

The three comparison rows never repeat a sentence (each row takes the next-ranked sentence),
the Evaluation row keeps the abstract's casing (`UAVs`, not `uavs`) and gives every number
its phrase (`mission completion time by 12 %`), and the gate reports the margin to the ACT
threshold. A README check pins the concept labels the screen shows.

The remaining checks prove the radar is not UAV-specific: BibTeX parsing, concept extraction
from pasted papers, profile persistence across a restart, a **labor-economics** profile that
ACTs on a new economics preprint and stays SILENT on an off-topic one, a **medical** abstract
judged into Method/Constraint/Evaluation with no domain vocabulary, the overlap recomputed from
its published components, and the profile API refusing an empty profile and deleting only
user-created ones.

---

## LangChain Personal Agent Hackathon — requirement map

| Requirement | Where |
|---|---|
| A user with a goal | `config/profiles/uav_rl.json` — research line, own library, thresholds |
| An event, local replay accepted | `lab-radar watch`: a paper or a CFP dropped in an inbox folder, or a timed arXiv scan, runs the pipeline with no button; plus `data/scenarios.json` (6 fixtures per profile), live arXiv, a pasted paper (`/api/score`) and a pasted CFP (`/api/cfp`) |
| Deep Agents for the core task, with a read tool | `judges.DeepAgentJudge` — `create_deep_agent` + `read_paper`, `list_my_work`, `read_my_work`, `search_my_work`; **the default path in `auto`**; its `verdict` after reading is the second key of every ACT — only `collides` lets the score act, and a judge that fails holds the paper instead of letting the rule act; its second look reads papers the score silenced and can raise a paraphrased collision to HOLD (falls back to Claude, then to the deterministic writer, and the card says which) |
| A result usable immediately | 3-line comparison, BibTeX, reading-queue entry, and the entry appended to your `references.bib`; for a CFP, the deadline appended to `deadlines.ics` |
| Control: silence by default, approval before external effect | gates + a LangGraph approval graph that pauses at `interrupt()` with a SQLite checkpointer and is resumed by your Approve / Reject (`Command(resume=…)`); the queue write and the `references.bib` append (the one file outside the radar's own state; `LAB_RADAR_BIB`) happen only on your tap, the same paper is never written twice, a different paper with a clashing key gets a suffix, a pasted paper is an `@misc` with no invented arXiv link, LaTeX specials are escaped and any backslash command other than an accent (`\input`, `\write`, `\def` …) is written as text, and replay approvals go to a demo copy. Queuing a hold writes its entry too. Holds wait in **On hold**; rejection learning follows the words of your reason, is previewed before you confirm, never lowers the profile's collision concepts, and each rejection can be undone on its own |
| Trace of input, evidence, tool calls, action/hold reason | `logs/traces.jsonl`, trace drawer, `/api/traces` |
| 5+ execution records (act, silence, hold, reject) | 7 per demo run, reproducible; `lab-radar check` fails if a keyed run misses one of act / silence / hold / reject |

With a key, the Deep Agents path is the default judgement step and returns the same
structured contract as the deterministic writer; without one, the deterministic judge
produces the same three rows from the same signals. Both paths are covered by the test
suite through injected replies, and the agent call is capped at 90 s before the run falls
back. `lab-radar check` runs the live path in one command: it runs the demo, prints which
judge wrote each table with its tool calls, tokens and quote check, and exits non-zero if any
candidate fell back to the deterministic writer. Run with a key (claude-sonnet-5-5), it ended
`3/3 candidate(s) judged by deep_agent` and `outcomes ACT yes  SILENT yes  HOLD yes  REJECTED
yes`, each candidate in three model rounds with 3/3 quotes verbatim.

Evidence in the repo: `docs/screenshot.png` (the dashboard after the page-load seed),
`docs/samples/demo_traces.jsonl` (both profiles' demo runs, 14 records, deterministic judge),
and `docs/samples/deep_agent_trace.json` — the ACT card's trace from that keyed `lab-radar
check` run: the Deep Agents judge's tool calls (`read_paper`, `list_my_work`, `read_my_work`),
token counts and verbatim quotes. The whole keyed run is in `docs/samples/keyed_check_traces.jsonl` (7 records:
act, silence, duplicate, two holds, rejection, approval), with the console output of that
`lab-radar check` and of the keyed `lab-radar eval` in `docs/samples/keyed_check_output.txt`
and `docs/samples/keyed_eval_output.txt`.

---

## How it was built

Developed with an AI coding assistant (Claude Code), which is why most commits name
"Claude" as author; the design, the research profile and the evaluation labels are mine.
The submitted version is the commit tagged `submission`.

---

## Layout

```
lab-radar/
├─ app.py                  FastAPI: JSON API + static dashboard
├─ src/lab_radar/
│  ├─ engine.py            pipeline nodes, LangGraph wiring, runs, approvals, feed
│  ├─ scoring.py           concept coverage + TF-IDF/bigram overlap, novelty, duplicates
│  ├─ keywords.py          concepts extracted from the researcher's own papers
│  ├─ profiles.py          presets, user profiles, profile building
│  ├─ judges.py            domain-neutral heuristic / Claude / Deep Agents + quote check
│  ├─ arxiv_client.py      real export.arxiv.org Atom client with cache
│  ├─ store.py             ledger, approvals, queue, preferences (atomic JSON)
│  ├─ tracing.py           append-only JSONL
│  └─ bibtex.py            .bib generation
├─ config/profiles/        uav_rl.json, llm_security.json
├─ data/                   scenarios.json, library.json, seed_ledger.json
│                          (user_profiles.json / user_library.json appear at runtime)
├─ web/                    index.html, styles.css, app.js
├─ tests/                  pytest checks + Atom fixture
├─ logs/traces.jsonl       created at runtime
└─ state/                  created at runtime
```

---

## Provenance and limits

- **Replay fixtures are synthetic.** The six demo papers per profile and the CFPs do not exist; they are
  labelled `replay fixture` in the UI so the demo stays deterministic and can be re-run by a
  judge with no key and no network. `Live arXiv Scan` uses the real API.
- `data/library.json` is the real bibliography of the UAV preset, not seed text. Every entry
  names the record it was read from: `kmpl_2026` from the article's repository
  (`github.com/Gagiwoo/KMPL`: title, authors, venue, DOI from `CITATION.cff`; the numbers in its
  abstract from `manuscript/tables/tab_main.tex` and `tab_equal_margin.tex`), `jkss_2026` from
  the publisher record and its published abstract (`doi.org/10.9709/JKSS.2026.35.1.079`), and
  the in-press and conference entries from the author page (`dodo-port.github.io`), which is
  also where the wildfire result (generated identifiers 16 → 4 on one clip) is documented. The
  in-press and conference entries carry a title and no abstract, because none is public; nothing
  is filled in to make them score better. The two LLM Security library entries are synthetic,
  attributed to "LLM Security demo persona" and marked `"synthetic": true`, since that profile
  is a demo persona.
- The overlap score is lexical — TF-IDF cosine, bigrams and facet phrases — not
  embedding-based. It is explainable by design, and every component is printed. Swapping in
  embeddings would be a change to `scoring.py` alone.
- Concept extraction needs text: an abstract gives far better concepts than a bare title, and
  a `.bib` entry without an abstract contributes little. Keywords you type are used verbatim
  as the strongest concepts. The tokenizer reads Latin script: a profile made only of Korean
  titles and abstracts extracts no concepts (the API says so with a 422); add the English
  abstract or type keywords.
- `LEXICAL_FULL = 0.20` is a calibration, not a law: across the bundled fixtures, pairs on the
  same research line score 0.05–0.08 blended lexical overlap against the real UAV bibliography
  and 0.09–0.24 against the synthetic LLM demo library, while a paper from another field stays
  under 0.03. A real bibliography shares less wording than a synthetic one, so the UAV preset
  sets `act_threshold` to 0.50 rather than 0.55: a direct collision there reaches 0.55 through
  concept coverage (0.70 of the weight) plus 0.08 of lexical signal. `LEXICAL_FULL` is one
  constant in `scoring.py`; `act_threshold` and `hold_floor` are per-profile settings, so a
  profile in a very different writing style can be calibrated without touching the code.
- The demo's ACT clears the UAV line by +0.045. That margin is structural, not tuned per
  scene: the concept score is normalised over the profile's top three concept weights plus
  headroom, so a paper that fully matches the two core concepts (multi-UAV planning, turn-rate
  constraint) and nothing else reaches concept 0.60, and the UAV bibliography adds little
  lexical signal. The second key covers the rest: the same scene still needs a `collides`
  verdict, and scene 5 shows a higher score (0.59) held back by it.
- **Reach without a model is limited, and measured.** `lab-radar eval` feeds
  `data/eval/uav_rl.json` through the real scan path in batches of one live scan (12), so the
  per-scan second-look budget applies as it would live (`--mode paste` scores each case alone).
  The UAV facets were widened (paraphrases such as "bank angle", "yaw rate", "heading change",
  "collision avoidance") and a non-technical exclusion added while looking at the *tuning*
  split, so its score flatters the profile. The *held-out* split was written after the facets
  were frozen — 24 of its 30 cases by a separate writer that never saw the profile — and nothing
  was tuned on it. Offline (deterministic judge, no second look):

  | Split | Collisions surfaced (ACT or HOLD) | Noise surfaced |
  |---|---|---|
  | tuning (16 cases) | 8 / 8 | 0 / 8 |
  | held-out (30 cases) | **5 / 15** | **2 / 15** |
  | held-out, Deep Agents judge (keyed) | **10 / 15** | **2 / 15** |

  Without a model, two of three held-out collisions stay silent: most of them score 0.23–0.27,
  just under the hold floor, because they say the problem in other words ("cannot pivot in
  place", "non-holonomic multi-aircraft"). Two held-out noise papers are held for a look (ground
  vehicles and automated cars with curvature limits). Catching the misses is what the second
  look is for, and it needs a key. With a key (claude-sonnet-5-5, three second looks per
  scan) held-out recall rose to 10/15 with noise unchanged at 2/15 (the same two held papers).
  Five collisions are still missed: four were never picked for a second look (among them the
  0.05 paraphrase the test suite raises with a scripted model), and the judge read the fifth
  and called it not a collision. Nothing was tuned after this run.
- Retention is bounded: the ledger keeps the last 20 000 seen papers, the last 2 000 decided
  approvals and 40 learned negative terms per profile (`store.py`); past those the oldest go,
  so a very old duplicate can alert again.
- An arXiv revision with a changed title or abstract is scored again (*revised since …*); a
  re-crawl with the same content stays a duplicate.
- A paste from a PDF or a .tex file reads like plain text: soft hyphens, zero-width characters
  and full-width letters are folded, `\emph{…}`-style commands keep their text and `$\le$`
  becomes ≤, for pasted papers and arXiv abstracts alike.
- CFPs are pasted, not crawled: real CFP pages are unstructured and would need per-site
  parsers, so you give each source's deadline (and pages, URL) and the radar compares them.
  Dates in ISO and written-out forms are normalised, with a time or time zone after them
  (`23:59 AoE`); a range, a camera-ready or notification date, or a year more than three
  years out holds; slash dates (`01/08/2027`) are ambiguous,
  so a call that gives only those is held, not put on the calendar.
- Nothing leaves your machine and nothing outside the radar's own state is written without
  your tap. An approval (or queuing a hold) writes two things: the local reading queue and
  one entry appended to `references.bib` (`LAB_RADAR_BIB`); an approved CFP appends one event
  to `deadlines.ics` (`LAB_RADAR_ICS`). Removing a queue item is traced. State files are
  written under a cross-process lock, so the dashboard and `lab-radar watch` can share a home.
  `references.bib` and `deadlines.ics` are written through a temporary file and renamed (a
  symlinked file is written through to its target), and
  only the radar's own calendar event is touched: your other events, to-dos, time zones and
  calendar name stay byte for byte, CRLF included (a file that is not iCalendar is refused, not overwritten).
- The trace is an HMAC chain (key in `logs/.trace_key`, created on first use): each line carries
  the MAC of its content and of the line before it, and a head file records the last one, so
  `lab-radar verify` (or `GET /api/verify`, the badge in the trace drawer) names the first line
  that was edited, inserted, removed or reordered. The head is MAC'd too, so a cut tail
  shows, and the next line chains from the signed head, not from the cut file, so it keeps
  showing after later writes. Every trace your runs, approvals, holds and decisions point at
  must be in the log, and a signed high-water mark kept in `state/` must be in it too, so
  restoring an older log together with its head shows as a rollback (unless `state/` is rolled
  back with it). Lines are written as ASCII JSON, so a U+2028 in a pasted title cannot split one,
  and a line with a key written twice fails. After a reseal, `verify` is green only with a
  `resealed` note (when, and what failed before), the badge says *resealed*, and the archived
  log must still match the SHA-256 recorded at the reseal.
  Anyone who can read the key file can forge it, so this is tamper *evidence* against edits of
  the log alone, not protection from someone with your account. After a failure,
  `lab-radar verify --reseal` keeps the broken log aside untouched and starts a chain that names
  it and its SHA-256.

MIT.
