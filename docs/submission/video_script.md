# 데모 영상 대본 / Demo video script

- **길이:** 2분 50초 안팎. Arbiter는 2~3분이 필수이고, LangChain도 3분짜리 영상이 필요합니다.
  한 편을 찍어 두 대회에 모두 씁니다.
- **언어:** LangChain용은 한국어 내레이션(A), Arbiter(Devpost)용은 영어 내레이션(B)입니다.
  화면은 같으니 한 번 녹화하고 내레이션만 두 번 입히면 됩니다. 영어 자막을 달면 한 편으로도
  충분합니다.
- **화면:** 브라우저(대시보드)만 씁니다. 슬라이드는 쓰지 않습니다. 마지막 장면에만 터미널을
  잠깐 보여 줍니다.

## 녹화 전 준비

```bash
cd lab-radar
rm -rf state logs                     # 깨끗한 상태에서 시작
export LAB_RADAR_TODAY=2026-12-11     # CFP 장면의 날짜를 고정
export ANTHROPIC_API_KEY=...          # 있으면 (권장). 없으면 아래 "키 없이" 문구로 녹화
python app.py                         # http://localhost:8000
```

- 브라우저 확대는 125%, 창 크기는 1440×900 정도로 맞춥니다.
- 키가 있으면 먼저 `lab-radar check`를 한 번 돌려, 마지막이
  `3/3 candidate(s) judged by deep_agent`로 끝나는지 확인합니다. 상단 알약이 빨간색
  (`fell back on N`)이면 녹화 전에 원인을 해결하세요.
- second look 장면에 쓸 초록을 메모장에 미리 복사해 둡니다(맨 아래).

---

## 장면표

| 시간 | 장면 | 화면 동작 |
|---|---|---|
| 0:00–0:18 | 문제 | 대시보드 첫 화면. 프로필 이름과 한 줄 소개에 커서. |
| 0:18–0:38 | 조용함 | **Run 6-scenario demo** 클릭. SILENT 카드와 DUP 카드의 `0 model calls`, 이유 한 줄을 확대. |
| 0:38–1:15 | ACT | ACT 카드를 펼침: 3줄 비교와 인용, 점수 `0.55 · +0.045 vs act`, BibTeX → **Approve** → 읽기 목록. |
| 1:15–1:40 | 두 번째 열쇠 | 장면 5의 HOLD 카드: 점수 0.59인데도 HOLD. 칩(*held by judge* 또는 *held by rule*)을 확대. |
| 1:40–2:00 | CFP 보류 | CFP 카드: 1월 8일 대 1월 15일, 확인 목록. **On hold** 목록. |
| 2:00–2:20 | 거절과 학습 | 라이브 카드 하나를 거절: 이유를 입력하면 미리보기가 바뀜 → 확정 → *Undo what this taught*. |
| 2:20–2:35 | 개인화 | 프로필을 **LLM Security**로 바꿈: 같은 UAV 논문이 0.01 SILENT, 도구 오염 논문이 ACT. |
| 2:35–2:50 | 기록과 마무리 | 추적 서랍 열기 → 배지 `chain intact`. (키가 있으면) 터미널에서 `lab-radar check`의 마지막 줄. |

## 자동 녹화본 (자막 + 음성 나레이션)

`docs/submission/record_demo.js`가 대시보드를 실제로 조작하며 이 장면표대로 녹화합니다.
화면 하단에 자막이 나오고, `make_narration.py`로 만든 음성(edge-tts)이 자막마다 깔립니다.

```bash
pip install edge-tts
python docs/submission/make_narration.py ko --keyed     # 자막별 음성 + 길이 (키 없이 찍을 땐 --keyed 빼기)
rm -rf state logs
ANTHROPIC_API_KEY=... LAB_RADAR_TODAY=2026-12-11 python -m uvicorn app:app --port 8023 &
node docs/submission/record_demo.js ko                   # 또는 en
python docs/submission/cut_video.py ko                   # 모델 대기 구간을 잘라내고 음성을 얹어 mp4로
```

- 서버에 키가 있으면 키용 자막을 쓰고, 모델을 기다리는 구간(데모 실행 약 20초, 붙여넣기 약 7초,
  두 번째 프로필 약 23초)은 `cuts.json`에 기록했다가 잘라냅니다. 자막에서 "편집으로 줄였다"고 밝힙니다.
- 판정관의 결과는 실행마다 달라질 수 있습니다. 자막과 다른 결과(장면 1이 ACT가 아님, 0.59 카드가
  판정관 보류가 아님, 붙여넣은 논문이 ACT가 아님)가 나오면 스크립트가 멈추고, 다시 녹화하면 됩니다.
  0.59 카드에서 Deep Agents가 인용 검사에 걸려 Claude로 넘어간 경우에는 그 사실을 말하는 자막으로 바뀝니다.
  장면 1(ACT)이 Deep Agents가 아닌 판정관으로 쓰였으면 자막이 틀리므로 멈춥니다.
- 한국어 음성은 자막을 읽지 않고 `narration_ko.json`의 말하기용 대본을 읽습니다(ko-KR-HyunsuMultilingualNeural, +16%).
  `cut_video.py ko --no-voice`는 자막만 있는 판을 만듭니다.
- 2026-12-13 녹화본: 한국어 2분 55초, 영어 2분 47초. 둘 다 키를 넣고 녹화했고, fallback 없이
  Deep Agents가 판정했습니다. 그 전의 두 번은 0.59 카드에서 인용 검사 실패로 Claude fallback이 났습니다.

---

## A. 한국어 내레이션 (LangChain)

**0:00 문제**
> 저는 다수 무인기 경로계획을 연구합니다. arXiv 키워드 알림을 걸어 두면 일주일에 40편 가까이가
> 오는데, 제 연구와 정말 겹치는 건 한두 편입니다. 이미 읽은 논문은 다른 이름으로 또 옵니다.
> Lab-Radar는 반대로 일합니다. 겹치지 않으면 말하지 않고, 확신이 없으면 버리지 않고 보류합니다.

**0:18 조용함**
> 여섯 장면 데모를 돌려 보겠습니다. 배터리 벤치마크 논문은 "쿼드콥터"라는 단어만 겹쳐서
> 조용히 넘어갑니다. 모델 호출은 0번이고, 왜 조용했는지 한 줄이 남습니다. 이미 받은 산불 논문은
> 모델을 부르기 전에 중복으로 걸러집니다.

**0:38 ACT**
> 이 논문은 다릅니다. 선회율 제약을 받는 다수 무인기 경로계획, 바로 제 문제입니다. 제 논문과
> 방법, 제약, 평가 세 줄로 비교하고, 각 줄에는 초록의 원문 인용이 붙어 있습니다. 인용은 코드가
> 한 글자씩 대조합니다. 승인 버튼을 눌러야만 제 references.bib과 읽기 목록에 들어갑니다.
> 승인은 LangGraph의 interrupt로 멈춰 있다가 제 버튼으로 이어집니다.

**1:15 두 번째 열쇠**
> 이 카드는 점수가 0.59로 방금 ACT보다 높은데 보류입니다. 알림을 하려면 열쇠가 두 개
> 필요합니다. 점수, 그리고 논문을 직접 읽은 판정관입니다.
> *(키가 있을 때)* Deep Agents 판정관이 read_paper와 read_my_work 도구로 두 논문을 읽고,
> 충돌이 아니라 "관련 있음"이라고 판단했습니다. 판정관은 알림을 막을 수는 있지만 혼자 만들 수는
> 없습니다.
> *(키가 없을 때)* 지금은 키 없이 돌리고 있어서 두 번째 열쇠는 프로필의 충돌 규칙입니다. 칩에
> "held by rule"이라고 정직하게 표시됩니다. 키를 넣으면 이 자리를 Deep Agents 판정관이 맡습니다.

**1:40 CFP 보류**
> 학회 마감일도 같습니다. 워크숍 페이지는 1월 8일, 본 학회 페이지는 1월 15일이라고 합니다.
> 서로 다르면 캘린더에 넣지 않고, 무엇을 확인해야 하는지 목록을 줍니다. 서로 다른 두 사이트가
> 같은 날짜를 말할 때만 캘린더 후보가 됩니다. 보류한 것은 제가 결정할 때까지 여기 남습니다.

**2:00 거절과 학습**
> 거절하려면 이유를 써야 합니다. "not now"라고 쓰면 아무것도 배우지 않는다고 미리 알려 주고,
> 주제를 말하면 그 단어만 배웁니다. 확정한 뒤에도 이 거절이 가르친 것만 따로 되돌릴 수 있습니다.

**2:20 개인화**
> 프로필은 제 논문에서 만들어집니다. LLM 보안 연구자로 바꾸면, 방금 그 무인기 논문은 0.01로
> 조용해지고 도구 오염 논문이 알림이 됩니다.

**2:35 마무리**
> 모든 판단은 입력, 근거, 도구 호출, 이유와 함께 위조를 검출할 수 있는 기록으로 남습니다.
> Lab-Radar, 제 연구와 정말 겹치는 논문만 알려 주는 개인 에이전트입니다.

---

## B. English narration (Arbiter / Devpost)

**0:00 Problem**
> I research multi-UAV path planning. My arXiv keyword alert sends me about forty papers a week,
> and one or two actually matter. Lab-Radar is built for the opposite trade: say nothing that
> doesn't collide with my work, and hold what it is unsure of instead of dropping it.

**0:18 Silence**
> Let's run the six-scene demo. This battery benchmark only shares the word "quadcopter", so it
> stays silent: zero model calls, and a one-line reason. This wildfire paper was already
> delivered, so it is stopped as a duplicate before any model runs.

**0:38 Act**
> This one is different: turn-rate-constrained multi-UAV planning, exactly my problem. It is
> compared with my own paper on method, constraint and evaluation, and every row carries a quote
> from the abstract that the code checks word for word. Nothing is written until I approve:
> the approval graph pauses at a LangGraph interrupt, and my tap resumes it.

**1:15 The second key**
> This card scores 0.59, higher than the alert, and it is held. Acting needs two keys: the
> score, and a judge that read the paper.
> *(with a key)* The Deep Agents judge read both papers with its tools and called it related,
> not a collision. The judge can stop an alert; it can never raise one on its own.
> *(without a key)* I'm running without an API key, so the second key here is the profile's
> collision rule, and the chip says "held by rule". With a key, the Deep Agents judge takes
> this seat.

**1:40 CFP hold**
> Deadlines work the same way. The workshop page says January 8th, the main page says the 15th.
> When sources disagree, nothing goes to the calendar; I get a checklist instead. Only two
> independent sites stating the same plain date make a calendar entry, and only after my tap.

**2:00 Reject and learn**
> A rejection needs a reason, and the radar previews what it will learn before I confirm.
> "Not now" teaches nothing; naming a topic teaches that term. And each rejection can be undone
> on its own.

**2:20 Personalization**
> The profile is built from my own papers. Switch to an LLM-security researcher, and the same
> UAV paper drops to silent while a tool-poisoning paper becomes the alert.

**2:35 Close**
> Every decision is logged with its input, evidence, tool calls and reason, in an HMAC-chained
> trace that detects edits, deletions and rollbacks. Lab-Radar: act only on real collisions.

---

## second look 장면용 초록 (키가 있을 때 1:15 장면 뒤에 추가 가능)

제목: *Learning Feasible Maneuvers for Multi-Drone Pursuit under Turn Constraints*

> We study pursuit with several drones whose turning is constrained by their dynamics. Each
> pursuer runs a learned policy whose actions are restricted to kinematically feasible
> maneuvers. With four pursuers in simulation the capture time drops by a fifth compared with
> an unconstrained policy that is projected afterwards.

- 키 없음: 점수 0.05로 SILENT입니다. 정직한 오프라인 결과이니 그대로 말하면 됩니다.
- 키 있음: 판정관의 second look이 HOLD로 올립니다(*raised by judge*). "점수는 놓쳤지만 판정관이
  읽고 올렸다. 그래도 ACT가 아니라 HOLD까지만"이라고 말합니다.

## 녹화 후 체크

- [ ] 2분 30초 이상 3분 이하
- [ ] SILENT, ACT, HOLD, REJECTED 네 가지가 모두 화면에 나옴
- [ ] 키 없이 녹화했다면 "held by rule"을 정직하게 말함
- [ ] 개인 이메일, API 키, 다른 탭이 화면에 보이지 않음
- [ ] YouTube 등에 "일부 공개(unlisted)"로 올리고 링크를 두 대회 제출서에 붙임
