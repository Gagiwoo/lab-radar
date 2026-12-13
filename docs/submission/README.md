# 제출 자료 모음

| 파일 | 용도 | 남은 일 |
|---|---|---|
| `langchain_description_ko.md` / `.pdf` | LangChain 대회 설명서 (약 10쪽) | `{팀명}`, `{이름 · 소속}`, `{공개 저장소 URL}`, `{커밋 해시}`, 9절의 키 실행 결과 채우기 |
| `devpost_arbiter_en.md` | Arbiter Devpost 소개글 (영문) | `{public repo URL}`, `{video URL}`, 결과 표의 키 실행 칸 채우기 |
| `video_script.md` | 영상 장면표 + 한국어/영어 내레이션 | 녹화 |

PDF는 마크다운을 고친 뒤 다시 만들 수 있습니다.

```bash
pip install markdown
python docs/submission/build_pdf.py     # → docs/submission/langchain_description_ko.pdf
```

## 일정 (KST)

| 날짜 | 할 일 | 대회 |
|---|---|---|
| **12/14 (월) 20:00까지** | **팀명 확정**, AIFactory 참가 신청 + Luma 등록 | LangChain |
| 12/14까지 권장 | Arbiter 학생 자격 확인 (해당 없으면 Arbiter는 제출하지 않음), Devpost 가입 | Arbiter |
| 12/15–16 | API 키로 `lab-radar check` → `lab-radar eval` 실행, 결과를 설명서와 Devpost에 기입 | 둘 다 |
| 12/16–17 | 영상 녹화 (`video_script.md`) → YouTube 일부 공개 | 둘 다 |
| 12/18 | 저장소 정리 → 공개, 커밋 작성자 정리, 제출 커밋 고정 | 둘 다 |
| 12/19–20 | 설명서 PDF·Devpost 글 최종본, 미리 제출 | 둘 다 |
| **12/21 14:00** | **Arbiter 마감** | Arbiter |
| **12/21 20:00** | **LangChain 마감** | LangChain |

## 팀명 후보

- **Lab-Radar** (프로젝트명과 같음, 가장 무난)
- **Quiet Radar** (조용함이 기본이라는 핵심을 드러냄)
- **Two Keys** (두 개의 열쇠 설계를 강조)
- **SilentScout**
- **논문레이더**

## 키 실행 후 할 일

1. `lab-radar check`의 출력이 `3/3 candidate(s) judged by deep_agent`와
   `outcomes ACT yes  SILENT yes  HOLD yes  REJECTED yes`로 끝나는지 확인합니다.
2. ACT 카드의 추적 줄을 `docs/samples/deep_agent_trace.json`으로 저장합니다(완료: 대본 모델
   샘플은 삭제함). 카드 화면 캡처를 `docs/`에 넣는 일은 아직 남아 있습니다.
3. `lab-radar eval`의 held_out 줄을 설명서 9.1 표와 Devpost 결과 표에 적습니다. 결과가 나빠도
   그대로 적는 것이 정직성 항목에 유리합니다.
4. 설명서 9.2의 "키 실행" 항목에서 해당하는 문장을 남기고 나머지는 지웁니다.

## 저장소 공개 전 확인

- [ ] `git status`에 `state/`, `logs/`, `.env`, `data/user_profiles.json`, `data/user_library.json`이 없음
- [ ] GitHub에서 저장소 이름을 `lab-radar`로 바꾸고 공개로 전환 (문서의 주소는 이미 `Gagiwoo/lab-radar`로 맞춤)
- [x] AI 코딩 도구(Claude Code) 사용을 README·설명서·Devpost 글에 밝힘 (커밋 작성자는 그대로 둠)
- [x] 제출 버전은 태그 `submission`으로 고정 (문서에 기입함)
