# Demo & submission notes

## 3-minute video (LangChain submission needs one, Arbiter needs 2–3 min)

| Time | Shot | What to show |
|---|---|---|
| 0:00–0:20 | Problem | "My arXiv keyword alert sends 40 papers a week. 39 are noise, and the duplicate I already read comes back." |
| 0:20–0:42 | Silence | Click **Run 6-scenario demo**. Point at the SILENT and DUP cards: `0 model calls`, ledger hit. |
| 0:42–1:22 | Act | Open the ACT card: three comparison rows (Method / Constraint / Evaluation), each with a different verbatim quote, and the overlap margin against the ACT line (`0.55 · +0.045 vs act`). Show BibTeX, then **Approve** → reading queue. |
| 1:22–1:40 | Hold | Open the CFP card: conflicting deadline and length, check list, nothing auto-filed. Then **Score a paper → A call for papers**, give two sources (each with its page URL) the same future date in two formats (e.g. `8 Jan 2027`, `2027-01-08`; after that day use a later one, or start the server with `LAB_RADAR_TODAY=2026-12-11`): no conflict, an **Add deadline** card; approve it → `deadlines.ics`. Point at the **On hold** list: it stays there across scans until you queue or dismiss it. |
| 1:40–2:02 | The second key | Open the held card: overlap 0.59 — higher than the ACT card — yet HOLD. **Record this with a key**: the chip then says *held by judge* and the Deep Agents judge called it `related`. Without a key the chip says *held by rule* — say so on camera: the profile's collision rule is the second key, no model read it. Then **Score a paper**: paste the pursuit abstract below — the score silences it, and with a key the agent's second look raises it to HOLD (*raised by judge*). With a key, open a trace: the agent's `read_paper` / `list_my_work` / `read_my_work` calls and tokens. Say: "the score proposes, the agent disposes." |
| 2:02–2:22 | Reject | Show the REJECTED card, reason, and `Energy-aware planning 0.50 → 0.38`. Then reject one live card yourself: type a reason and the line under the box previews what it will teach (try "not now" → nothing; name the topic → that term). Confirm, then *Undo what this taught*. |
| 2:22–2:42 | Personalization | Switch the profile to **LLM Security**: the same UAV paper drops to 0.01 · SILENT; the tool-poisoning paper becomes ACT. |
| 2:42–3:00 | Bring your own papers | Press **+ New profile**, paste a `.bib` (or two arXiv ids), create it: the concepts appear; **Score a paper** scores any abstract against your own text, offline. Say that it survives a restart. |

Paste for the second-look shot (title *Learning Feasible Maneuvers for Multi-Drone Pursuit
under Turn Constraints*, a held-out case from `data/eval/uav_rl.json`):

> We study pursuit with several drones whose turning is constrained by their dynamics. Each
> pursuer runs a learned policy whose actions are restricted to kinematically feasible
> maneuvers. With four pursuers in simulation the capture time drops by a fifth compared with
> an unconstrained policy that is projected afterwards.

Without a key it is SILENT at 0.05 and the card says why; that is the honest offline result.
For the "reacts to an event" shot, run `lab-radar watch --inbox ~/papers` in a terminal and
drop a `.txt` (title line, then abstract) into the folder: the decision prints, and the card
appears in the dashboard on refresh.

Record the terminal showing `pytest -q` → 333 passed at the end, or the trace drawer with seven
records. Keep the camera on the browser; no slides.

When you run it with a key, the header pill reads `deep_agent` and each ACT card says
`judged by deep_agent · verdict collides · N model rounds · 3 quoted, all verbatim`; its trace shows the
agent's own `read_paper` / `list_my_work` / `read_my_work` calls with its model rounds and
tokens — that is the shot for the "Deep Agents does the core task" requirement. If the pill
turns red (`fell back on N`), the card names the reason: fix it before recording.

Before recording, start clean (`rm -rf state logs`): a second live scan of the same query
shows the papers as duplicates by design.

## Submission checklist

**LangChain Personal Agent Hackathon — 2026-12-21 20:00 KST**
- [ ] Apply on AIFactory *and* register on Luma (both are required)
- [ ] Team name fixed before 2026-12-14 20:00
- [ ] 10-page description (problem, before/after, requirement map — README has the material)
- [ ] 3-minute video with a silence, a hold and a rejection scene
- [ ] Public repo at a fixed commit + README + example data + run steps
- [ ] 5+ execution records (one demo run produces 7)
- [ ] Commit one keyed trace as evidence: after `lab-radar check`, copy the ACT card's trace
      line to `docs/samples/deep_agent_trace.json` (and delete the `.scripted.json` stand-in), plus
      a screenshot of the card to `docs/`
- [x] Run `lab-radar check` once with `ANTHROPIC_API_KEY` set: it must end with
      `3/3 candidate(s) judged by deep_agent`, the line `outcomes ACT yes  SILENT yes  HOLD yes
      REJECTED yes`, and exit 0. Its output is also a good last shot
      for the video (the agent's tool calls, tokens and the 3/3 quote check)

**Arbiter Hacks V1 — 2026-12-21 14:00 KST**
- [ ] Student eligibility confirmed first; do not submit if it is not
- [ ] Public repo + 2–3 minute video (both are required; missing either is ineligible)
- [ ] Devpost description: what it is, how it works, what comes next
- [ ] Optional live URL (Render/Fly):
      `LAB_RADAR_HOST=0.0.0.0 LAB_RADAR_ALLOWED_HOSTS=<your-app>.onrender.com uvicorn app:app --host 0.0.0.0 --port $PORT`
      (without the allowed host every request with that Host is refused with 421, by design; binding 0.0.0.0 alone does not turn the check off), **without**
      `ANTHROPIC_API_KEY` (the API has no login; a public URL with a key lets anyone spend it).
      `python app.py` binds 127.0.0.1 unless `LAB_RADAR_HOST` says otherwise, and cross-site
      POSTs are refused either way.

**Before pushing**
- The library (`data/library.json`) is already the real bibliography of the UAV preset; every
  entry names its `source`. Add any new paper the same way, with its `source`.
- Set the commit author to the GitHub identity that will own the repo.
- Check `git status` has no `state/`, `logs/`, `.env`, `data/user_profiles.json`,
  `data/user_library.json`.

## Useful commands

```bash
pytest -q
python app.py                       # http://localhost:8000
LAB_RADAR_JUDGE=deep python app.py  # needs a key + deepagents
curl -s localhost:8000/api/traces.jsonl | wc -l
```
