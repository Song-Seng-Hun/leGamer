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
