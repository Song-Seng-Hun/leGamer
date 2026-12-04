# leGamer Backlog (v0.2+ 아이디어 및 확장 후보)

> 주의: 아래 항목들은 v0.1 최소 경로 완료 이후 검토할 설계 후보이며, v0.1 필수 범위에 섞지 않는다.  
> 출처: `LEGAMER-DESIGN-R1` (24개) + `LEGAMER-DB-R2` (20개) Codex 설계 검토 + 웹캠 시선/VTuber 표정 확장 메모.

---

## 1. 데이터셋 & 라벨 컴파일러

| 후보 | 얻는 것 / 검증할 조건 |
|---|---|
| **raw→label compiler version/hash** | 같은 원시 녹화를 다른 Hz/codebook으로 재사용; 라벨 변경이 모델 개선처럼 섞이지 않도록 버전 고정 |
| **손실 표현 가능성 통계** | 틱 내 다중 edge, 모션 포화, 미지원 액션 비율을 BC 학습 전에 수치로 확인 |
| **held duration / edge timing label** | 탭과 홀드를 유지하면서 저주파 행동표의 시간 손실 완화 |
| **fixed-size signal blocks** | 연속된 상태/행동 창을 row별 dict 조립 없이 블록 단위로 빠르게 반환 |
| **frame provenance signature** | 같은 녹화에서 나온 인접 클립이 train/eval로 갈라지는 데이터 누출 차단 |
| **sample-to-original inspector** | 학습 샘플 하나에서 원시 이벤트와 실제 영상 프레임·시각을 한 번에 역추적 |
| **reproducible episode manifest** | 스키마·라벨러·codebook·모델 adapter를 고정해 서로 다른 모델 간 공정 비교 |

## 2. 영상 압축·디코딩 최적화

| 후보 | 얻는 것 / 검증할 조건 |
|---|---|
| **frame-request coalescing** | 한 배치 안의 같은 GOP/중복 프레임을 한 번만 디코딩; 실제 sample/sec로 검증 |
| **seek amplification 지표** | 요청 프레임 수 대비 실제 디코딩된 프레임 수 비율로 GOP·샘플러 효율 진단 |
| **캐시 manifest** | 인코더·리사이즈·프로필·버전 변경 시 캐시를 명시적으로 무효화 |
| **정지 구간 compact index** | 변화 없는 화면의 저장·디코딩 중복 절감; 단 키 홀드 시간과 분포는 그대로 보존 |
| **작은 UI 원본 ROI archive** | 전체 고해상도 보관 대신 작은 글자·타깃 주변만 경제적으로 보존 (crop 누락 위험 점검) |
| **멀티스케일 policy observation** | 저해상도 전체 맥락 + 커서 근처 고해상도; 원본 좌표변환과 augmentation 공동 적용 |
| **화면 텍스트 작업 golden set** | 압축·리사이즈가 OCR이나 정밀 클릭 단서를 망가뜨리지 않는지 자동 검출 |
| **AV1 오프라인 아카이브 후처리** | H.264로 수집·학습한 뒤 장기 보관용으로만 AV1 재인코딩 검토 |

## 3. 정책 학습·실행 품질

| 후보 | 얻는 것 / 검증할 조건 |
|---|---|
| **성공·실패·복구 에피소드 묶기** | 오라클 완벽 성공만 보고 실전 빗나감에서 회복 못하는 문제 완화 |
| **사용자 correction boundary** | 사용자 개입(takeover) 앞뒤를 분리해 실패한 정책 행동을 정답 시연에 섞지 않음 |
| **이벤트 중심 샘플링 + 분포 보정** | 클릭/전환의 희소성 완화; 쉬운 idle을 버려 실제 분포 평가를 왜곡하지 않도록 보정 |
| **실행 지연을 입력 feature로** | `capture → decision → accept → execute` 지연 분포를 모델·스케줄러가 인지 |
| **오래된 관측 mask와 age** | 멈춘(freeze) 화면을 정상 새 관측처럼 학습하는 오류 감소 |
| **action / effect disagreement 큐** | 입력은 나갔지만 화면 효과가 없었던 사례만 따로 모아 원인 분석 |
| **latency / drop replay injector** | 같은 녹화로 관측 지연·프레임 누락 취약성 스트레스 테스트 (반사실 환경 효과 주장 금지) |
| **입력 device profile별 normalization** | UI 픽셀, FPS raw counts, 게임 감도를 섞어서 평균내지 않음 |

## 4. 오디오 & 운영 안전

| 후보 | 얻는 것 / 검증할 조건 |
|---|---|
| **audio source turn tags** | 사용자 마이크 / 게임 시스템음 / 에이전트 자기 음성을 명확히 구분 (없는 출처 추정 금지) |
| **WASAPI Process Loopback** | Windows build 20348+ 확인 후 에이전트 자기 출력 제외 + 음향 에코 별도 관리 |
| **quota-aware local recorder budget** | 남은 디스크 용량 및 큐 상한 초과 시 무음 유실 대신 명시적 중단 처리 |
| **독립 크래시 복구 감시(watchdog)** | 실제 OS 입력 단계에서 I/O 데몬 비정상 종료 시 눌린 키를 풀어주는 외부 안전장치 |

## 5. 발화(STT)·계획·웹캠(시선/VTuber) DB 확장 후보 (R2)

| 후보 | 얻는 것 / 검증할 조건 |
|---|---|
| **Webcam gaze & VTuber blendshapes extractor** | 웹캠 원본을 저장하지 않고도(`retain_media=False`) 시선 벡터·표정(ARKit/MediaPipe blendshapes)·헤드포즈만 `derived/face_rig`로 경량 저장; 원본 보존 시 사후 재추출 가능 |
| **Causal snapshot inspector** | 특정 decision 시각을 고르면 당시 보였던 partial/plan만 재구성해 사후 final과 나란히 비교 |
| **Transcript correction distance** | partial→final 수정량과 지연을 측정해 언제 final-only 정책이 유리한지 판단 |
| **Commit UX** | 사용자가 계획 문장을 확인·제출한 순간을 명확한 계획 활성화 시점으로 기록 |
| **Plan retract vs cancel 구분** | STT 오인식으로 취소된 경우(`retract`)와 플레이어 의도 변경(`cancel`)을 분리 |
| **Intended audience** | 플레이어 혼잣말, 에이전트 명령, 녹화 코멘트를 구분 (command 라벨을 OS 실행 승인으로 해석 금지) |
| **Unspoken task view** | 정적 task goal과 실시간 발화 계획을 분리해 말하지 않은 목표를 transcript에 지어넣지 않음 |
| **No-audio provenance** | 원음 미보존 사실을 명시해 재전사 시 조용한 실패 대신 불가 사유 반환 |
| **Revision-pinned export** | 데이터 export마다 사용한 STT run과 plan reducer 버전을 고정 |
| **Text-only replay** | 마이크 장치 없이도 partial/final/cancel 이벤트를 같은 Assembler에 넣어 테스트 |
| **Typed-plan baseline** | STT 오차 영향을 분리해 목표 조건부 UI BC가 먼저 작동하는지 검증 |
| **Latency-conditioned transcript policy** | partial/final age를 모델 입력으로 넣는 후속 실험 |
| **Human correction provenance** | 사람이 사후 수정한 transcript를 live 원문과 구분하고 수정자·시점 기록 |
| **Plan mismatch labels** | 계획은 X였지만 행동은 Y였던 실패·복구 사례 보존 (후행 행동으로 계획 원문 덮어쓰기 금지) |
| **Unknown / abstain intent** | 모든 발화를 억지로 plan/reaction 중 하나에 분류하지 않음 |
| **Privacy export profiles** | `screen-only`, `text-only`, `media-no-face`, `face-rig-only` 등 명시적 export 조합과 파생물 목록 |
| **Device switch segmentation** | 마이크/웹캠 교체·재시작 시 clock mapping을 새 `track_id`로 분리 |
| **Missingness dashboard** | `disabled / unavailable / silent / dropped`를 따로 집계해 수집 실패가 학습 분포에 숨지 않게 함 |
| **Selective transcript retention** | 실패·교정 구간 텍스트 보존은 사전 규칙으로만 적용 (사후 유리한 사례 선별 금지) |
| **Evidence-linked plans** | 계획 추출 근거인 `text_event_id`/오디오 구간을 역추적해 잘못된 의도 추론 교정 |
| **Task / participant / template splits** | UI 목표·화면 템플릿·사용자 중 어떤 일반화를 평가하는지 manifest에 명시 |

## 6. 데스크톱 트레이 UX & 실시간 오버레이 HUD (Step 5)

| 후보 | 얻는 것 / 검증할 조건 |
|---|---|
| **우측 하단 시스템 트레이 + 아이콘 컨트롤 바** | 긴 한글 메뉴 대신 0.1초 만에 인식되는 아이콘(`●` 녹화 / `■` 저장·중지 / `✕` 취소 / `⊞` 창 선택 / `🛑` 긴급 정지 / `🔊🎤📷` 옵셔널 트랙 토글)과 상태 색 표시(회색/빨강/노랑/파랑) + 전역 단축키 |
| **하단 실시간 입력 HUD (Input Overlay)** | 녹화 중 눌린 키·마우스 버튼 하이라이트 및 마우스 이동 방향 화살표를 실시간 표시해 입력 기록 정상 여부를 눈으로 즉시 확인 |
| **하단 실시간 STT 자막 바** | STT 활성화 시 `partial`(흐림) → `final`(선명) 텍스트를 하단 자막으로 표시 (`intents/text_events` 슬롯 연동) |
| **클릭 통과 + 캡처 제외 오버레이** | `WS_EX_TRANSPARENT`로 게임 조작 비방해 + `SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE)`로 오버레이가 학습용 녹화 영상에 절대 찍히지 않도록 차단 |

---

## 7. 범용 게임화 · V-JEPA-LM 인사이트 · 무학습 데이터 공장 (2026-12-02~03)

> 출처: V-JEPA-LM (arXiv:2611.17831) 분석 및 범용 PC 게임 에이전트 설계 논의.

| 후보 | 얻는 것 / 검증할 조건 |
|---|---|
| **V-JEPA-LM Spectral Bridge (고정 PCA 브리지)** | 동결 모델 출력의 공통 배경 성분(Step 6C에서 99.88% 관측)을 학습 데이터에서 1회 계산한 고정 PCA 중심화·회전·단위분산 스케일링 + 얇은 MLP로 제거 |
| **반사실적 쌍(Counterfactual) 5~10% 혼합** | 기존 녹화본의 좌우 반전(`dx` 부호 + `A↔D`/`←↔→` 반전), 역재생, 속도 변형, 정지 프레임 쌍을 추가 라벨 없이 생성해 배경 shortcut 차단 및 데이터 효율 대폭 향상 |
| **시공간 튜브(2+ 프레임 묶음) 비전 입력** | 단일 프레임 인코딩의 움직임 소실(`d≡0`) 해소; 단, V-JEPA 계열의 OCR 약점을 보완하기 위해 장축 768px·멀티스케일 크롭과 병행 |
| **브리지 워밍업(0.6~0.8%) → 1단계 통합 학습** | 복잡한 다단계 정렬 대신 짧은 브리지 워밍업 직후 단일 스테이지 학습 + 프레임당 소형 토큰 유지로 6GB VRAM·속도 최적화 |
| **장축 768px 등비 저장·입력 (`768×432` 등)** | `256×256` 찌그러짐 대신 16:9 등비 유지로 작은 UI 글자·아이콘 보존; 계층/슬롯 압축 + 신규 프레임 1장 인코딩으로 6GB VRAM 내 동작 검증 |
| **[실전 필수 교체] `HiTPrecisionBridge` 임시 `avg_pool2d(4,4)` 제거** | Step 8B/8C의 `64×64 → 16×16` 단순 평균 풀링("초파리 눈")은 메모리 검증용 임시 다리이며 **최종 실전 탑재 금지** — 눈 업그레이드 단계에서 학습형 다운샘플링(Stride Conv / Patch Merging) + 중심부 고해상도 줌인(768px / Fovea)으로 반드시 교체 |
| **프로세스별 자동 폴더 + 다중 게임 블렌딩 (`MixedGameDataset`)** | 창 `PID`→`*.exe` 자동 폴더 분류, 게임별 균형 가중치 샘플링(단순 합치기 방지), `ui_client_px` vs `game_raw_counts` 프로파일 구분 유지 |
| **범용 초기 가중치 패키지 (게임 비의존)** | ① 비전: 2D 좌표 `(u,v)`·윤곽·색상대비·프레임차이 초기 필터 ② 키보드: 키 뭉치 구조(`WASD↔방향키`, `1~0`/`F1~F12`, `QERF`/`ZXC`, `Shift/Ctrl/Alt`, `Esc/Tab/Enter`) ③ 사용률 기반 부드러운 바이어스 + `H-nets` 글자 임베딩(`I/M/B` 등) 연결 |
| **무학습 알고리즘 합성 데이터 공장 (선택형 플러그인)** | RL 비용 0원으로 타자/산성비(OCR+오타복구), 짝맞추기(기억력), Minimax/MCTS(턴제), A\*/BFS(미로·다단계), 물리 궤적(에임/타이밍) 대량 생성 (`source_kind="synthetic_teacher"`로 실녹화와 엄격 분리) |
| **기하학적 보조 손실 (MPE, arXiv:2611.38504)** | 768px 눈·행동 헤드 학습 시 2D 화면 좌표(격자)·마우스 이동 각도(원), 추후 `H-nets` 숫자 토큰(나선)에 맞는 기하학적 보조 손실을 적용해 소량 데이터 학습 효율 A/B 검증 (추론 속도용 아님; 안 맞는 도형 강제 금지) |
| **Lumine 1+2 통합 레시피 (`arXiv:2511.08892` + `2612.02332`)** | ① **학습 레시피(Lumine 1)**: `Base(무음 녹화 기본 조작) → Instruct(지시문 연결) → Thinking(선택적 생각)` 3단계 커리큘럼 + 의미 없는 Idle ~95%·로딩·카메라 흔들림 필터링(의도적 기다림은 샘플링 보존) + 무음 녹화 구간 사후 자동 지시문(캡션) 라벨링 ② **장기 기억·실행(Lumine 2)**: `BoundedSession` **SASH(Sliding-And-Sawtooth Hybrid)** 2단 창(장기 에피소드 요약 위 칸 + 단기 톱니 아래 칸, 생각 발생 시 리셋) + GDN 상태 체크포인팅 + 뇌 5 Hz(200ms)·손 20~30 Hz 청크 실증 기준 ③ Apache 2.0 `LumineResearch/Lumine2-data`(134개 게임, ~8,800시간) 다중 게임 일반화·포맷 참고 후보 |
| **Rust 부분 이관 후보 3곳 (실전 스케일 단계)** | 설계 안정화 전까진 Python 유지, 실전 병목 시 순차 이관: ① **1순위**: OS 입력 실행기·안전 워치독(`exec/driver.py`, 30Hz 무지터 + 크래시 키 해제) ② **2순위**: 768px 30~60fps 화면 캡처·RawInput 수집(`capture/`, zero-copy로 게임 렉 최소화) ③ **3순위**: 대용량 원시 로그→라벨 컴파일·Idle 95% 필터(`core/window_labels.py`, `PyO3` 멀티코어). *(FFmpeg·PyArrow·PyQt5 UI는 이관 불필요)* |
| **자율 기본 + 중간 개입 교정형 시스템 1 (Step 9C)** | 기본은 혼자 계속 자율 플레이하다가, 외부 시스템 2·사용자 지시가 들어오면 방향을 즉시 교정해 수행하고, 지시가 끝나면 멈추지 않고 다시 자연스럽게 자율 플레이로 복귀: ① 자율→교정→자율 복귀 전환 학습(Condition Dropout + `Base→Instruct→Thinking`) ② 외부 명령(`[SYS2]`/`[USER]`) vs 자기 혼잣말(`[SELF]`) 구분 태그로 개입 시 즉각 교정 ③ 비동기 지시 슬롯 + 완료/시간 경과 시 자동 해제(`IDLE` 복귀)로 옛 지시에 묶이지 않고 계속 자율 활동 |
| **Lumine 2 (9B) 교사 증류 파이프라인 (클라우드 / 16~24GB+ GPU 여건 시)** | ① 인간 녹화에 없는 `Thinking + Action` 라벨 자동 생성 ② 우리 150M 모델이 실수·헤맨 구간만 교사에게 교정받는 DAgger 증류 ③ 새 게임 기초 체력 부트스트랩. *(실제 실행 전 가중치 라이선스 확인 필수; 교사 천장 돌파는 RL/실플레이로 보완; Step 9E 증류기 + Step 11 Lumine 2 파서 재사용)* |
| **NAS 콜드 아카이브 → 로컬 `E:` 세그먼트 스테이징 매니저** | 촬영 완료된 게임 폴더는 NAS 창고로 아카이브하고, 학습 직전 게임별 목표 시간만큼 1분 세그먼트(`episode_id`)만 로컬 `E:` 스테이징 폴더로 복사해 `MixedGameDataset`으로 블렌딩 (네트워크 랜덤 시크로 인한 GPU 대기 병목 방지) |

---

## 8. Haru식 통합 멀티모달 아키텍처 (영구 설계 원칙, 2026-12-03)

> `leGamer`는 "화면을 행동으로 번역하는 단독 봇"이 아니라, **`H-nets` 중앙 뇌의 공통 플라톤 공간에서 손(행동)과 입(텍스트)이 동시에 생성되는 Haru식 통합 구조**를 최종 목표로 고정한다.

1. **눈(Vision) = Prefix + HiT 복원 태스크 학습**:
   - 눈 토큰은 행동 토큰으로 직접 번역되는 것이 아니라, 중앙 뇌의 앞쪽 문맥(Prefix/슬롯)으로 플라톤 공간에 입력된다.
   - Step 9B(768px 눈 교체) 이후 본격 눈 학습에서는 단순 행동 모방(BC) 손실에만 의존하지 않고, **HiT 복원 태스크(VAE-Free U-Net 이미지 재구성 디코더 손실)**를 함께 학습해 새 UI·게임 일반화력을 확보한다.
2. **입력 결합 = 플라톤 공간 더하기 (`PlatonSlotFusion`)**:
   - 화면(Vision)·텍스트(Text)·행동 상태(Action)·오디오(Audio)는 각 모달리티 전용 `PAD`/`IDLE` 벡터와 함께 Lv3 공통 플라톤 공간에서 **더하기(`+`)**로 결합되어 중앙 뇌(`CentralHybridLM`)로 들어간다.
3. **출력 생성 = 같은 플라톤 토큰에서 손 AR + 텍스트 AR 동시 생성**:
   - 중앙 뇌가 업데이트한 **동일한 플라톤 은닉 토큰(`last_hidden`)**에서:
     - **손 디코더(`ActionHNet`)**는 다음 마우스·키보드 행동을 **자기회귀(AR)**로 생성하고,
     - **텍스트 디코더(`H-nets`)**는 다음 말·생각 텍스트를 **자기회귀(AR)**로 동시에 생성한다 (말할 내용 없으면 `IDLE`, 움직일 내용 없으면 `IDLE`).
   - 생성된 행동과 텍스트는 다음 틱의 화면과 다시 더해져 중앙 뇌로 피드백되는 통합 루프를 완성한다.
4. **현재 연결 상태 추적 (Step 11 / `245dfa7` 기준, CPU 327건 통과 · 실게임/6GB GPU 미검증)**:
   - 🟢 구현·연결 완료: `PlatonSlotFusion` 더하기 입력 결합, 손(`ActionHNet`) AR 출력, 768px 자체 HiT 눈 기본 승격 및 독립 사전학습(9B/9D), 다중 게임 트레이 녹화·한글/ROM 안전 폴더명·마이크 WAV·품질 단축키(9C/9F/9G/10B/10D), 전문가 교사 증류·자동 채점 ReST·BC→RL 미세조정(9E/9H/9I), 행동+대화 동시 학습 LoRA+SpeakGate(10A), 5Hz 뇌+20Hz 손 청크 실행기(10C), Lumine 2 데이터셋 스트리밍 변환기(11).
   - ⬜ 후속 연결 필수: ① 실제 게임 트레이 녹화 + RTX 2060(6GB) 150M 실학습/5Hz 추론 검증, ② Lumine 2 SASH 2단 장기 기억 창, ③ 가변 길이 액션 경계 학습(`ChunkStopGate`), ④ 실제 OS 실행용 외부 크래시 키 해제 워치독, ⑤ 실녹화 축적 후 눈의 HiT 복원 태스크 및 중앙 뇌 경량 적응.

---

## 9. 옵션·피처 플래그 운영 영구 지침 (2026-12-03, 사용자 확정)

> 개선 사항이 기본 `OFF` 옵션으로 덕지덕지 쌓여 AI 컨텍스트 밖으로 묻히는("유령 옵션 무덤") 현상을 원천 방지하기 위한 영구 기준 (`H-nets` / `leGamer` 공통 적용).

1. **항상 이득이 되는 개선** → 옵션으로 두지 말고 **기본 채택(기본 경로)**으로 승격한다.
2. **항상 손해를 주는 시도** → 옵션으로 남기지 말고 **즉시 삭제**한다.
3. **평소에는 `OFF`, 특정 상황에서는 `ON`이 유리한 기능** → 사용자가 매번 켜도록 방치하지 말고 **그 특정 상황 전용 경로(예: GPU 실시간 추론 런타임)에 기본 포함**시킨다.
4. **그것도 아니라 애매한 선택지** → 코드 내 **플래그 설명(docstring/주석)에 명확한 설명과 "언제 켜야 하는지"**를 적고, **AI가 참고하기 쉬운 문서(`docs/FEATURE_FLAGS.md` 또는 각 레포 `docs/`)에도 동일하게 명시**한다.
