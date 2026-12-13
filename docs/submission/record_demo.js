// Records the demo video by driving the real dashboard with Playwright.
//
//   LAB_RADAR_TODAY=2026-12-11 python -m uvicorn app:app --port 8023   (fresh: rm -rf state logs)
//   node docs/submission/record_demo.js ko    # Korean captions
//   node docs/submission/record_demo.js en    # English captions
//
// Output: a .webm in docs/submission/video/ (convert with ffmpeg, see video_script.md).
// No narration track: captions are drawn on the page. Without an API key the second key
// is the profile's rule, and the captions say so. With a key on the server the model
// captions are used, the model waits are listed in cuts.json, and cut_video.py removes them.

const { chromium } = require("playwright");
const path = require("path");
const fs = require("fs");

const LANG = process.argv[2] === "en" ? "en" : "ko";
const BASE = process.env.LAB_RADAR_URL || "http://127.0.0.1:8023/";
const OUT = path.join(__dirname, "video", LANG);
fs.mkdirSync(OUT, { recursive: true });
// Optional narration (make_narration.py): caption text -> seconds of speech. When present,
// each caption stays up at least as long as its voice line.
const NARRATION_FILE = path.join(OUT, "narration.json");
const VOICE = fs.existsSync(NARRATION_FILE) ? JSON.parse(fs.readFileSync(NARRATION_FILE, "utf8")) : {};
const HASVOICE = Object.keys(VOICE).length > 0;

const T = {
  ko: {
    intro1: "다수 무인기 경로계획 연구자의 arXiv 키워드 알림: 일주일에 약 40편, 정말 겹치는 건 1~2편.",
    intro2: "Lab-Radar는 반대로 일합니다. 내 연구와 겹치지 않으면 말하지 않고, 확신이 없으면 버리지 않고 보류합니다.",
    demo: "여섯 장면 데모를 실행합니다. (가상의 논문, 실제 판단 파이프라인)",
    silent: "배터리 벤치마크: '쿼드콥터'라는 단어만 겹침 → SILENT. 모델 호출 0회, 이유 한 줄만 남깁니다.",
    dup: "이미 받은 산불 논문의 재크롤링 → 모델을 부르기 전에 중복으로 걸러집니다.",
    act1: "선회율 제약 다수 무인기 경로계획 — 바로 내 문제. ACT입니다.",
    act2: "내 논문과 방법·제약·평가 세 줄로 비교. 각 줄은 초록의 원문 인용이고, 코드가 글자 단위로 대조합니다.",
    bib: "BibTeX 초안. 승인하기 전에는 내 references.bib에 아무것도 쓰지 않습니다.",
    approve: "승인 → LangGraph interrupt()에서 기다리던 승인 그래프가 이어지고, 읽기 목록과 references.bib에 추가됩니다.",
    hold1: "이 논문은 점수 0.59로 방금 ACT보다 높은데도 HOLD. 알리려면 열쇠가 두 개 필요합니다: 점수, 그리고 논문을 읽은 판정관.",
    hold2: "지금은 API 키 없이 실행 중이라 두 번째 열쇠는 프로필의 충돌 규칙입니다(held by rule). 키를 넣으면 Deep Agents 판정관이 이 자리를 맡습니다.",
    cfp1: "CFP: 워크숍 페이지는 1월 8일, 본 학회 페이지는 1월 15일. 출처가 다르면 캘린더에 쓰지 않습니다.",
    cfp2: "확신 없는 것은 '보류' 목록에 남아 내가 결정할 때까지 기다립니다.",
    score: "새 논문을 직접 붙여넣어 봅니다.",
    scored: "선회율 제약이 있는 농업용 다수 UAV 커버리지 → ACT.",
    reject1: "거절하려면 이유가 필요합니다. 'not now'처럼 아무것도 가리키지 않으면 아무것도 배우지 않는다고 미리 보여 줍니다.",
    reject2: "주제를 말하면 그 단어만 배웁니다. 확정 전에 무엇을 배울지 미리 보여 줍니다.",
    undo: "거절마다 '이 거절이 가르친 것'만 따로 되돌릴 수 있습니다.",
    profile1: "프로필은 내 논문에서 만들어집니다. LLM 보안 연구자로 바꿔 봅니다.",
    profile2: "같은 무인기 논문은 0.01로 조용해지고, 도구 오염(tool poisoning) 논문이 알림이 됩니다.",
    trace: "모든 판단은 입력·근거·도구 호출·이유와 함께 HMAC 체인 기록으로 남고, 수정·삭제·되돌리기를 검출합니다.",
    outro: "Lab-Radar — 내 연구와 정말 겹치는 논문만 알려 주는 개인 연구 에이전트.",
  },
  en: {
    intro1: "A multi-UAV planning researcher's arXiv keyword alert: about 40 papers a week, one or two that matter.",
    intro2: "Lab-Radar makes the opposite trade: say nothing that doesn't collide with my work, and hold what it is unsure of instead of dropping it.",
    demo: "Running the six-scene demo (synthetic papers, the real decision pipeline).",
    silent: "A battery benchmark shares only the word 'quadcopter' → SILENT. Zero model calls, one line of reason.",
    dup: "A re-crawl of a paper already delivered → stopped as a duplicate before any model runs.",
    act1: "Turn-rate-constrained multi-UAV planning — exactly my problem. ACT.",
    act2: "Compared with my own paper on method, constraint and evaluation; each row is a verbatim quote the code checks word for word.",
    bib: "A BibTeX draft. Nothing reaches my references.bib before I approve.",
    approve: "Approve → the LangGraph approval graph paused at interrupt() resumes, and the paper lands in my reading queue and references.bib.",
    hold1: "This one scores 0.59, higher than the alert, yet it is HELD. Acting needs two keys: the score, and a judge that read the paper.",
    hold2: "Running without an API key, the second key is the profile's collision rule ('held by rule'). With a key, the Deep Agents judge takes this seat.",
    cfp1: "A call for papers: the workshop page says Jan 8, the main page says Jan 15. Sources disagree → nothing goes to the calendar.",
    cfp2: "Anything unsure waits in the On hold list until I decide.",
    score: "Now I paste a new paper myself.",
    scored: "Agricultural multi-UAV coverage under a turn-rate limit → ACT.",
    reject1: "A rejection needs a reason. 'not now' names nothing, and the preview says nothing will be learned.",
    reject2: "Name the topic, and it learns that term — previewed before I confirm.",
    undo: "Each rejection's lesson can be undone on its own.",
    profile1: "The profile is built from my own papers. Switch to an LLM-security researcher.",
    profile2: "The same UAV paper drops to 0.01 and stays silent; a tool-poisoning paper becomes the alert.",
    trace: "Every decision is logged with its input, evidence, tool calls and reason, in an HMAC chain that catches edits, deletions and rollbacks.",
    outro: "Lab-Radar — act only on real collisions.",
  },
}[LANG];

// With a model judge configured (ANTHROPIC_API_KEY on the server) these replace the
// keyless captions. The model's wait is cut from the video; the caption says so.
const K = {
  ko: {
    demo: "여섯 장면 데모를 실행합니다. API 키를 넣어 Deep Agents 판정관(Claude)이 실제로 논문을 읽습니다. 판정을 기다리는 약 45초는 편집으로 줄였습니다.",
    act2: "판정관이 도구로 새 논문과 내 논문을 읽고 방법·제약·평가 세 줄로 비교했습니다. 각 줄의 인용은 코드가 초록과 글자 단위로 대조합니다.",
    hold2: "판정관이 이 논문을 읽고 충돌이 아니라고 보아 보류했습니다(held by judge). 판정관은 알림을 멈출 수는 있지만, 점수 없이 알림을 만들지는 못합니다.",
    hold2fb: "여기서 Deep Agents는 초록에 없는 인용을 적어 인용 검사에 걸렸습니다. 그래서 Claude 판정관이 대신 읽고, 충돌이 아니라고 보아 보류했습니다. 상단의 'fell back on 1'이 그 표시입니다.",
    score: "새 논문을 직접 붙여넣어 봅니다. 판정관이 읽는 동안의 대기는 편집으로 줄였습니다.",
  },
  en: {
    demo: "Running the six-scene demo with an API key: the Deep Agents judge (Claude) really reads the papers. The ~45 s wait for its verdicts is cut from this video.",
    act2: "The judge read the new paper and my own with its tools, and compared them on method, constraint and evaluation; the code checks every quote against the abstract word for word.",
    hold2: "The judge read this paper and held it as not a collision ('held by judge'). The judge can stop an alert, but it cannot raise one without the score.",
    hold2fb: "Here the Deep Agents judge quoted words that are not in the abstract, so the quote check failed. The Claude judge read the paper instead and held it as not a collision; 'fell back on 1' at the top says so.",
    score: "Now I paste a new paper myself. The wait while the judge reads it is cut.",
  },
}[LANG];

// `node record_demo.js ko --list [--keyed]` prints the caption lines (for make_narration.py).
if (process.argv.includes("--list")) {
  const lines = Object.assign({}, T, process.argv.includes("--keyed") ? K : {});
  console.log(JSON.stringify([...new Set(Object.values(lines))]));
  process.exit(0);
}

const SCORE_PAPER = {
  title: "Coverage Planning for Agricultural UAV Swarms with Turning Limits",
  abstract:
    "Agricultural spraying with a UAV swarm wastes time in turns because fixed-wing sprayers have a limited turn rate. " +
    "We plan coverage paths for multiple UAVs that respect this limit and minimise overlap between field strips. " +
    "Field-scale simulation with six UAVs shows 11 % shorter missions than boustrophedon coverage.",
};

const OVERLAY = `
(() => {
  if (document.getElementById('rec-caption')) return;
  const style = document.createElement('style');
  style.textContent = \`
    #rec-caption { position: fixed; left: 50%; bottom: 26px; transform: translateX(-50%); z-index: 99999;
      max-width: 1100px; padding: 14px 24px; border-radius: 12px; background: rgba(16,24,36,.9); color: #fff;
      font: 600 21px/1.45 'Noto Sans KR', 'WenQuanYi Zen Hei', system-ui, sans-serif; text-align: center;
      box-shadow: 0 8px 30px rgba(0,0,0,.25); transition: opacity .35s; opacity: 0; pointer-events: none; }
    #rec-cursor { position: fixed; z-index: 100000; width: 22px; height: 22px; margin: -11px 0 0 -11px;
      border-radius: 50%; background: rgba(230,160,30,.45); border: 2px solid rgba(180,110,0,.9);
      pointer-events: none; transition: transform .12s; }
    #rec-cursor.down { transform: scale(.7); }
    .rec-hl { outline: 3px solid #e0a020 !important; outline-offset: 4px; border-radius: 8px;
      transition: outline-color .3s; }
  \`;
  document.head.appendChild(style);
  const cap = document.createElement('div'); cap.id = 'rec-caption'; document.body.appendChild(cap);
  const cur = document.createElement('div'); cur.id = 'rec-cursor'; cur.style.left = '720px'; cur.style.top = '450px';
  document.body.appendChild(cur);
  document.addEventListener('mousemove', e => { cur.style.left = e.clientX + 'px'; cur.style.top = e.clientY + 'px'; }, true);
  document.addEventListener('mousedown', () => cur.classList.add('down'), true);
  document.addEventListener('mouseup', () => cur.classList.remove('down'), true);
})();`;

(async () => {
  const browser = await chromium.launch();
  const context = await browser.newContext({
    viewport: { width: 1440, height: 900 },
    recordVideo: { dir: OUT, size: { width: 1440, height: 900 } },
  });
  const page = await context.newPage();
  const t0 = Date.now();
  const now = () => (Date.now() - t0) / 1000;
  const cuts = [];
  const shown = [];
  let speechEnd = 0;
  const health = await (await fetch(new URL("api/health", BASE))).json();
  const KEYED = health.judge && health.judge.mode !== "deterministic";
  if (KEYED) Object.assign(T, K);
  console.log(`judge: ${health.judge && health.judge.detail}`);
  // Wait for a model step, keeping `keep` seconds of the busy screen and cutting the rest.
  async function modelWait(done, keep = 2.5) {
    const start = now() + keep;
    await done();
    const end = now();
    if (end - start > 1) cuts.push([start, end]);
  }
  const wait = (ms) => page.waitForTimeout(ms);
  const overlay = () => page.evaluate(OVERLAY);

  async function caption(text, ms) {
    await overlay();
    // Never start a voice line before the previous one has finished.
    if (speechEnd > now()) await wait((speechEnd - now()) * 1000);
    if (text) shown.push({ t: now() + 0.25, text });
    if (text && VOICE[text]) speechEnd = now() + 0.25 + VOICE[text] + 0.35;
    await page.evaluate((t) => {
      const c = document.getElementById("rec-caption");
      c.style.opacity = 0;
      setTimeout(() => { c.textContent = t; c.style.opacity = t ? 1 : 0; }, 250);
    }, text);
    const base = ms || Math.max(3200, text.length * (LANG === "ko" ? 95 : 55) * (KEYED ? 0.95 : 1));
    // With a voice line, the next clicks and scrolls may run under its last 1.6 s.
    const voice = VOICE[text] ? Math.max(1200, VOICE[text] * 1000 - 1600) : 0;
    await wait(ms && ms < 1000 ? ms : voice || base);
  }
  async function show(locator, block = "center") {
    await locator.evaluate((el, b) => el.scrollIntoView({ behavior: "smooth", block: b }), block);
    await wait(HASVOICE ? 650 : 900);
  }
  async function hl(locator, on = true) {
    await locator.evaluate((el, o) => el.classList.toggle("rec-hl", o), on);
  }
  async function click(locator) {
    await show(locator);
    const box = await locator.boundingBox();
    await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2, { steps: HASVOICE ? 15 : 25 });
    await wait(HASVOICE ? 150 : 250);
    await locator.click();
    await wait(HASVOICE ? 400 : 600);
  }
  async function type(locator, text) {
    await click(locator);
    await locator.pressSequentially(text, { delay: LANG === "ko" ? 22 : 22 });
  }
  const card = (decision, n = 0) => page.locator(`#feed > [data-decision="${decision}"]`).nth(n);

  await page.goto(BASE, { waitUntil: "networkidle" });
  await overlay();
  await wait(800);

  // 1. Problem
  await hl(page.locator("h1").first());
  await caption(T.intro1);
  await caption(T.intro2);
  await hl(page.locator("h1").first(), false);

  // 2. Silence
  await click(page.locator("#run-demo"));
  if (KEYED) {
    await caption(T.demo, 100);
    await modelWait(() => page.waitForFunction(() => !document.getElementById("run-demo").disabled, null, { timeout: 240000 }), (VOICE[T.demo] || 5) + 0.8);
    await wait(800);
  } else {
    await caption(T.demo, 2600);
  }
  const silent = card("SILENT");
  await show(silent);
  await hl(silent);
  await click(silent.locator("[data-expand]"));
  await caption(T.silent);
  await hl(silent, false);
  const dup = card("SILENT_DUPLICATE");
  await show(dup);
  await hl(dup);
  await caption(T.dup);
  await hl(dup, false);

  // 3. Act
  const act = card("ACT");
  await act.waitFor({ timeout: 5000 });
  // The ACT captions describe the Deep Agents judge's tool use; refuse a take where it fell back.
  if (KEYED && !(await act.innerText()).includes("judged by deep_agent")) throw new Error("ACT card was not judged by deep_agent");
  await show(act, "start");
  await hl(act);
  await caption(T.act1, 3000);
  await click(act.locator("[data-expand]"));
  await show(act, "start");
  await caption(T.act2);
  await click(act.locator("[data-bibtex]"));
  await caption(T.bib, 3600);
  await click(page.locator("#modal-close"));
  await click(act.locator("[data-approve]").first());
  await caption(T.approve);
  await hl(act, false);

  // 4. The second key
  const held = page.locator('#feed > [data-decision="HOLD"]', { hasText: "0.59" }).first();
  await held.waitFor({ timeout: 5000 });
  if (KEYED && !(await held.innerText()).includes("held by judge")) throw new Error("0.59 card is not 'held by judge'");
  await show(held);
  await hl(held);
  await caption(T.hold1);
  const heldFellBack = KEYED && (await held.innerText()).includes("fallback");
  await caption(heldFellBack ? T.hold2fb : T.hold2);
  await hl(held, false);

  // 5. CFP hold
  const cfp = page.locator('#feed > [data-decision="HOLD"]', { hasText: "ICUAS" }).first();
  await show(cfp);
  await hl(cfp);
  const cfpExpand = cfp.locator("[data-expand]");
  if (await cfpExpand.count()) await click(cfpExpand.first());
  await caption(T.cfp1);
  await hl(cfp, false);
  await show(page.locator("#holds-card"));
  await hl(page.locator("#holds-card"));
  await caption(T.cfp2, 3200);
  await hl(page.locator("#holds-card"), false);

  // 6. Score a paper, reject it, undo
  await page.evaluate(() => window.scrollTo({ top: 0, behavior: "smooth" }));
  await wait(700);
  await click(page.locator("#score-btn"));
  await caption(T.score, 2200);
  await type(page.locator('#score-form [name="title"]'), SCORE_PAPER.title);
  await page.locator('#score-form [name="abstract"]').fill(SCORE_PAPER.abstract);
  await wait(900);
  await click(page.locator('#score-form button[type="submit"]'));
  const fresh = page.locator("#feed > [data-decision]", { hasText: "Agricultural UAV Swarms" }).first();
  if (KEYED) await modelWait(() => fresh.waitFor({ timeout: 240000 }));
  else await wait(2500);
  if ((await fresh.getAttribute("data-decision")) !== "ACT") throw new Error("pasted paper was not ACT: " + (await fresh.getAttribute("data-decision")));
  await show(fresh, "start");
  await hl(fresh);
  await caption(T.scored, 3000);
  await click(fresh.locator("[data-reject]").first());
  const reason = page.locator("[data-reject-form] input").first();
  await type(reason, "not now");
  await wait(1200);
  await caption(T.reject1);
  await reason.fill("");
  await reason.pressSequentially("boustrophedon coverage is not my topic", { delay: 35 });
  await wait(1500);
  await caption(T.reject2);
  await click(page.locator('[data-reject-form] button[type="submit"]').first());
  await wait(1500);
  const rejected = page.locator("#feed > [data-decision]", { hasText: "Agricultural UAV Swarms" }).first();
  await show(rejected, "start");
  const undo = rejected.locator("[data-undo-learning]");
  if (await undo.count()) {
    await hl(undo.first());
    await caption(T.undo, 2600);
    await click(undo.first());
  } else {
    await caption(T.undo, 2600);
  }
  await hl(fresh, false).catch(() => {});

  // 7. Another researcher
  await page.evaluate(() => window.scrollTo({ top: 0, behavior: "smooth" }));
  await wait(700);
  await caption(T.profile1, 3000);
  await click(page.locator('[data-profile="llm_security"]'));
  await wait(1200);
  await click(page.locator("#run-demo"));
  if (KEYED) await modelWait(() => page.waitForFunction(() => !document.getElementById("run-demo").disabled, null, { timeout: 240000 }));
  else await wait(2500);
  const llmAct = card("ACT");
  await show(llmAct, "start");
  await hl(llmAct);
  await caption(T.profile2);
  await hl(llmAct, false);

  // 8. Trace
  await page.evaluate(() => window.scrollTo({ top: 0, behavior: "smooth" }));
  await wait(600);
  await click(page.locator("#trace-btn"));
  await wait(1200);
  await hl(page.locator("#trace-integrity"));
  await caption(T.trace);
  await click(page.locator("#drawer-close"));
  await caption(T.outro, 3800);
  await caption("", 600);

  const video = page.video();
  await context.close();
  await browser.close();
  const file = await video.path();
  const target = path.join(OUT, `lab-radar-demo-${LANG}.webm`);
  fs.renameSync(file, target);
  fs.writeFileSync(path.join(OUT, "cuts.json"), JSON.stringify({ keyed: KEYED, cuts, captions: shown }, null, 2));
  console.log(target, KEYED ? `keyed, cut ${JSON.stringify(cuts)}` : "keyless");
})().catch((err) => { console.error(err); process.exit(1); });
