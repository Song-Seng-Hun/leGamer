# leGamer 설계서 (v0.1 Baseline)

작성일: 2026-12-02  
근거: `LEGAMER-DESIGN-R1` & `LEGAMER-DB-R2` 설계 검토 (Codex-Window + Antigravity 합의)  
목표 환경: Windows 로컬 소비자 PC (16GB RAM / RTX 2060 6GB VRAM)

---

## 1. 목적과 핵심 철학

`leGamer`는 로봇 학습 파이프라인인 LeRobot의 효율성을 **PC·게임 에이전트(화면 + 마우스/키보드 + 선택적 오디오)**로 옮긴 독립 파이프라인이다.

핵심 목표는 모델을 새로 발명하는 것이 아니라, **하나의 관측·행동 계약으로 `녹화(record) → 재생(replay) → 데이터셋 학습(train) → 폐루프 평가(eval)`가 끊김 없이 이어지는 가벼운 데이터·실행 인프라**를 만드는 것이다.

### 5대 설계 원칙
1. **영상 기반 압축 저장 (LeRobot 철학)**: 화면을 PNG 묶음이나 거대한 비압축 배열로 쌓지 않고, **짧은 키프레임(GOP) H.264 MP4 영상 + Parquet 신호표**로 분리 저장해 용량과 메모리 부담을 극적으로 줄인다.
2. **원시 입력이 원본, 20Hz 표는 파생물**: 마우스·키보드 원시 이벤트(`raw/events`)를 그대로 보존하고, 학습용 20Hz(또는 60Hz) 행동표는 언제든 다시 컴파일한다. 한 틱 안의 더블클릭·빠른 연타를 조용히 뭉개지 않는다.
3. **단위별 행동 프로필 분리**: 창 내부 픽셀 이동(`ui_client_px`)과 3D/FPS 시점 회전용 마우스 원시 카운트(`game_raw_counts`)를 처음부터 별도 프로필로 관리한다.
4. **엄격한 인과성(Causality)**: 시각 $t$ 의 정책 입력은 반드시 `available_time <= decision_time`인 프레임·오디오만 사용한다. 미래 화면 누출과 오라클 정보 혼입을 구조적으로 차단한다.
5. **2-프로세스 분리 + 단일 소유권**: `torch`를 import하지 않는 **CPU I/O Owner**와 **GPU Policy Process**를 분리한다. 순수 행동 `codec`과 실행 계약의 단일 원본(SSOT)은 `leGamer`가 소유한다.

---

## 2. 영상 기반 데이터 압축 & `LeGamerDataset` 구조

### 2.1 왜 영상(MP4)으로 저장하는가?
- 256×256 RGB `uint8` 1프레임은 비압축 시 약 192KB(20fps 기준 분당 ~230MB), 1080p BGRA는 분당 수 GB에 달한다.
- 화면은 연속 프레임 간 변화가 적은 경우가 많아, **H.264 MP4 영상 압축**을 쓰면 화질 손실을 최소화하면서도 저장 용량을 수십 배 줄일 수 있다.
- 단, 일반 동영상처럼 키프레임 간격(GOP)이 길면 학습 시 랜덤 구간을 찾을 때(seek) 디코딩 비용이 폭증한다. 따라서 **`leGamer`는 "짧은 GOP + 묶음 디코딩"**으로 압축률과 랜덤 접근 속도의 균형을 잡는다.

### 2.2 RTX 2060 (Turing) 기준 초기 영상 설정
RTX 2060은 H.264 하드웨어 경로를 지원하지만 AV1 하드웨어 인코드/디코드 기본 장치가 아니다. 따라서 **H.264 8-bit**로 시작하고 AV1은 장기 보관용 후처리 후보로 둔다.

| 항목 | v0.1 초기값 | 변경 조건 |
|---|---|---|
| 틱 / 영상 | 20Hz / 최대 20fps | FPS 과제에서 시간 aliasing 확인 시 캡처만 상향 |
| GOP (키프레임 간격) | 10~20프레임 (0.5~1.0초), Closed GOP, 샤드 시작 IDR | 실제 seek 비용과 파일 크기 측정 후 조정 |
| B-frame | live 경로 0 | 오프라인 압축 이득이 디코딩 지연보다 클 때만 |
| 해상도 | 256 모델 관측 + 좌표변환 메타데이터 | 작은 글자/타깃 손실이 실패 원인일 때 512/ROI crop 검토 |
| 샤드 크기 | 30~120초 또는 64~256MiB | 파일 핸들·복구·전송 비용 관측 후 조정 |
| 품질 검수 | 작은 글자·커서·얇은 선 시각 검수 | PSNR 단일 수치에만 의존하지 않음 |

### 2.3 빠른 읽기 원칙 (16GB RAM / 6GB VRAM)
- **묶음 디코딩(Coalesced Decode)**: 4프레임 창을 4번 따로 seek하지 않고, 필요한 `frame_id`를 정렬·중복 제거해 이전 키프레임에서 한 번에 디코딩한다.
- **Uint8 유지**: 데이터셋과 공유 메모리는 `uint8`로 유지하고, GPU 배치 진입 시점에만 `float`/정규화를 수행한다. 전체 영상을 RAM/VRAM에 올리지 않는다.
- **제한된 워커 캐시**: Windows `spawn`에서 워커마다 메타데이터를 복제하지 않도록 `worker-local lazy open`을 쓰고, 디코딩 캐시는 전체 128~256MiB 바이트 예산으로 제한한다.
- **CPU 디코딩 우선**: 6GB 학습 시 NVDEC surface가 학습 VRAM을 갉아먹지 않도록 CPU 디코딩으로 시작하고, 실제 병목일 때만 GPU 디코딩과 비교한다.

### 2.4 논리 디렉터리 구조
LeRobot v3의 `미디어(MP4) + 표(Parquet) + 메타데이터` 분리 원칙을 따르되, Windows 원시 입력·오디오는 `leGamer` 확장으로 명시한다(공개 LeRobot v3 호환이 필요할 때는 검증된 별도 export adapter 제공).

```text
dataset_root/
├── meta/
│   ├── info.json                # schema, codec, profile, 활성화된 옵셔널 스트림 목록
│   ├── tasks.parquet            # task_id, goal_text
│   ├── episodes/*.parquet       # episode 경계, split, shard/time/row offsets, stream_mask
│   └── stats.json               # train split 전용 통계 (mask 반영)
├── videos/
│   ├── screen/*.mp4             # [필수] 독립 디코딩 가능한 샤드 시작점(IDR)
│   └── webcam/*.mp4             # [옵셔널] 플레이어 웹캠 영상 (별도 스트림/해상도)
├── frames/
│   ├── screen/*.parquet         # frame_id, PTS/timebase, capture_ns, available_ns, flags
│   └── webcam/*.parquet         # [옵셔널] 웹캠 프레임 인덱스 & validity/drop 표식
├── signals/*.parquet            # 컴파일된 틱 상태/행동, validity, raw event 범위, loss mask
├── raw/
│   ├── events/*.jsonl           # [필수] append-only 원시 입력 로그 (사후 Arrow/Parquet 압축 가능)
│   └── audio/                   # [옵셔널 — 각각 독립 토글]
│       ├── system/*.flac        #   컴퓨터/게임 소리 (스테레오)
│       ├── mic/*.flac           #   플레이어 마이크 소리 (모노)
│       └── index.parquet        #   source별 sample/time anchor & discontinuity
├── intents/
│   ├── text_events/*.parquet    # [옵셔널] append-only 발화/STT 수정 이력 (as-of 조회)
│   └── plan_events/*.parquet    # [옵셔널] 계획 생명주기 (create / revise / cancel)
├── derived/
│   └── face_rig/*.parquet       # [옵셔널] 웹캠 기반 시선(gaze)·VTuber 표정/헤드포즈 파생 신호
└── annotations/
    ├── outcomes/*.parquet       # 평가자 전용(oracle bbox, 성공 여부, 사람 교정) — 정책 비노출
    └── plan_action_links/*.parquet # 사후 계획↔실제 실행 구간 1:N / N:M 연결표 (정책 비노출)
```

### 2.5 크래시 안전 저장 (Finalize)
- 녹화기는 짧은 세그먼트 단위로 닫은 뒤 체크섬과 row offset을 검사하고 `manifest`에 커밋한다.
- 미완료 MP4/Parquet 파일은 완료 에피소드로 노출하지 않는다.

---

## 3. 시간축·인과성(`delta_timestamps`) 및 원시 이벤트

### 3.1 시간축 기준
- 내부 기준 시계는 I/O 데몬의 **QPC origin + frequency** 기반 `session-relative int64 ns`를 사용한다. UTC는 사람이 읽는 manifest에만 기록한다.
- 모든 프레임은 `capture_ns`(촬영 추정 시각)와 `available_ns`(프로세스가 실제 받은 시각)를 함께 저장한다.

### 3.2 인과성 규칙
- 20Hz 기준 관측 창 `[-0.15, -0.10, -0.05, 0]`초, 미래 행동 정답 `[0, 0.05, ..., (H-1)*0.05]`초.
- 시각 $t$ 의 정책 입력은 반드시 **`available_ns <= decision_ns`** 조건을 만족하는 프레임만 선택한다(양방향 nearest 검색 금지).
- 누락 구간은 이전 유효 프레임 재사용/패딩 여부와 `age_ns`를 함께 반환한다. 미래 프레임 보간 금지.
- 에피소드 경계 밖 참조 금지. 종료(terminal) 이후 행동 타깃은 loss mask로 제외.
- Live 추론과 오프라인 학습 모두 **동일한 `ObservationAssembler`**를 거친다.

### 3.3 원시 이벤트와 실행 기록 분리
- 실행 흐름은 **`proposed → accepted → executed → effect`** 4단계로 분리 기록한다.
  - 폐기된 제안(`stale` 등)을 실제 행동 정답으로 둔갑시키지 않는다.
  - OS에 입력을 넣었다는 사실(`executed`)과 화면에 실제 변화가 일어났는지(`effect`)를 구분한다.
- 한 틱 안에 다중 입력(`down→up→down→up` 등)이 발생하면 `signals` 표에 `collision / ambiguous` 플래그를 남겨 손실 마스킹하거나 별도 이벤트 디코더 과제로 분리한다.

---

## 4. 행동 프로필, 옵셔널 멀티스트림 & 의도·계획 DB 모델링

### 4.1 행동 프로필 분리
- `ui_client_px`: 창 내부 물리 픽셀 단위 상대 이동 + 정규화된 `cursor_uv ∈ [0, 1]²`.
- `game_raw_counts`: Raw Input 마우스 원시 카운트 + 감도/FOV/해상도 메타데이터. 커서가 잠긴 FPS에서는 `cursor_uv`를 유효하지 않음(`valid=False`)으로 표기하고 중심좌표로 위장하지 않는다.
- 63채널 4-상태(`0:keep / 1:down / 2:up / 3:click`) + 별도 `wheel_y` + 확정 텍스트 채널(`TEXT_COMMIT`).

### 4.2 독립 옵셔널 스트림 (컴퓨터 소리 / 플레이어 소리 / 플레이어 웹캠)
화면(`screen`)과 원시 입력(`raw/events`)만 필수 코어이며, 아래 3개 스트림은 **각각 독립적으로 켜고 끌 수 있는 옵셔널 트랙**이다.

사용자 UI에서는 단순한 독립 토글로 보여주되, 내부 스키마에서는 **3개 설정 축 + 실제 상태**를 분리해 "꺼둠", "원음/원본 미보존", "장치 오류"가 절대 섞이지 않게 한다:
- `capture_enabled`: 장치/오디오를 열어도 되는가
- `retain_media`: 원본 음성/웹캠 파일을 디스크에 남기는가 (예: `capture=True, retain_media=False`면 **원본 영상·음성은 저장하지 않고 STT 글자나 시선/표정 수치만 남기기** 가능)
- `use_in_policy`: 수집·보존하되 현재 정책 모델 입력에 넣을지 여부
- `track_status`: `active / unavailable / paused / ended` (중간 장치 끊김·재연결은 새 `track_id`와 구간 이벤트로 기록)

| 스트림 | 저장 위치 | 기본 포맷 | 핵심 규칙 |
|---|---|---|---|
| **컴퓨터 속 소리** (`audio_system`) | `raw/audio/system/*.flac` | 스테레오 FLAC + `index.parquet` | WASAPI loopback (`pu64QPCPosition`은 **100ns 단위** 변환). `capture_scope=endpoint_mix\|process_tree` 명시 (endpoint mix에는 알림·타 앱 소리도 섞일 수 있음) |
| **플레이어 소리** (`audio_mic`) | `raw/audio/mic/*.flac` | 모노 FLAC + `index.parquet` | 컴퓨터 소리와 절대 합치지 않음. `retain_media=False`로 text-only STT 운용 가능 (이 경우 원음 재전사 불가 명시) |
| **플레이어 웹캠** (`video_webcam`) | `videos/webcam/*.mp4` + `derived/face_rig/*.parquet` | H.264 MP4 (초기 후보 320×240, 5~10fps) + 선택 파생 표 | 주 용도: **시선(gaze) 추적 및 향후 VTuber용 표정(blendshapes)/헤드포즈 추출**. 화면과 별도 `stream_id`/좌표계 유지, 밀려도 화면/조작기를 막지 않음. `retain_media=False`로 **얼굴 영상 없이 시선·표정 수치만** 저장 가능 |

- 오디오 샘플 상태는 `valid`, `silent`, `dropped`, `timestamp_error`를 서로 다른 값으로 저장한다.
- v0.1 최소 경로(합성 UI BC)에서는 3개 옵셔널 스트림을 모두 OFF(`capture_enabled=False`)로 두고 빈 파일을 강제 생성하지 않는다.

### 4.3 발화(`text_events`), 계획(`plan_events`), 실행 연결(`plan_action_links`) 분리
발화 원문(STT), 계획의 생성·수정·취소, 실제 실행 구간 연결은 발생 시각과 수정 규칙이 다르므로 **3개의 작은 Parquet 표**로 분리한다(별도 DB 서버 없음).

1. **`intents/text_events/*.parquet` (append-only 발화 수정 이력)**:
   - 키: `text_event_id` (PK), `episode_id`, `utterance_id`, `revision_seq`, `supersedes_text_event_id`(nullable), `derivation_run_id`.
   - 내용: `origin` (`live_stt|offline_stt|manual_text|system_note`), `status` (`partial|final|corrected|retracted`), `text`, `language`, `speaker_id/role` (`unknown` 허용), `confidence`(nullable, 미제공 시 0/1로 채우지 않음), `source_track_id`(nullable).
   - 시간: `content_start_ns / content_end_ns`(발화 구간)와 `available_ns`(정책 계약에 공개된 시각; live 필수, offline은 `null`)를 분리.
   - **규칙**: 실시간 STT가 `"왼쪽 문"`(1.2초 partial) → `"왼쪽 문 말고 오른쪽 문"`(2.1초 final)으로 바뀌어도 이전 행을 덮어쓰지 않고 새 revision을 쌓는다. 시점 $t$ 조회는 `available_ns <= t`인 최신 revision을 고른다(`as-of` 조회).

2. **`intents/plan_events/*.parquet` (계획 생명주기)**:
   - 키: `plan_event_id` (PK), `episode_id`, `plan_id`, `revision_seq`, `supersedes_plan_event_id`(nullable), `parent_plan_id`(optional).
   - 내용: `op` (`create|revise|cancel`), `text`, `source_text_event_ids`(정확한 revision ID 목록, 가변 참조 금지), `available_ns`, `declared_target_start_ns / end_ns`(선언한 예상 구간, nullable).
   - 자유 발화 하나에 계획·설명·감탄이 섞일 수 있으므로 `kind`를 필수 단일 enum으로 강제하지 않고 `unknown/null`을 허용한다. v0.1에서는 필요 시 **사용자가 직접 commit한 확정 계획** 하나로 시작한다.

3. **`annotations/plan_action_links/*.parquet` (평가자 전용 사후 실행 연결)**:
   - `plan_id` / 특정 `plan_event_id` ↔ 실제 실행된 `raw_event` 또는 `receipt` 구간을 **1:N / N:M**으로 연결 (`relation=attempted|completed|aborted|unmatched`).
   - 중단→재개된 계획도 중간 무관 구간 없이 정확히 연결하며, **live 정책 loader에는 절대 노출하지 않는다**.

### 4.4 데이터 뷰(View) 분리 — 실시간 인과성 vs 사후 목표 학습
- **`live_asof`**: 실제 당시 공개된 입력(`available_ns <= decision_ns`)만 사용. `offline_stt`와 `available_ns=null`은 구조적으로 제외(`start_ns`로 대체 금지).
- **`hindsight_goal`**: 오프라인 STT나 사후 정리된 계획을 목표 조건으로 학습하는 별도 설정. export manifest에 명시하며, 실시간 자발적 계획 이해 성적과 절대 섞어 보고하지 않는다.
- **`label_only`**: 오프라인 전사·의도·`plan_action_links`를 평가·타깃 전용으로만 사용.

### 4.5 엔티티 관계 요약 (Database Modeling)
각 엔티티는 **고유 PK/FK로 연결**하고, `session-relative int64 ns` 시간축은 exact equality join이 아니라 **인과성 `as-of` / 구간 조회**에만 사용한다.

```text
Dataset(dataset_id, schema_version)
 └─ Episode(episode_id, session_epoch, split, default_task_id)
     ├─ Stream(stream_id, modality, capture/retain/policy)
     │   └─ TrackInstance(track_id, clock_id, active_intervals)
     │       ├─ Frame(frame_id)       ──▶ videos/{screen,webcam}/*.mp4  [screen 필수, webcam 옵셔널]
     │       ├─ AudioPacket(packet_id)──▶ raw/audio/{system,mic}/*.flac [옵셔널]
     │       └─ FaceRigSample         ──▶ derived/face_rig/*.parquet    [옵셔널: 시선/VTuber 표정]
     ├─ RawEvent(event_id)            (원시 키보드/마우스)               [필수]
     ├─ Signal(labeler_version, tick) (컴파일된 20Hz 틱 표)              [파생]
     ├─ TextEvent(text_event_id)      (append-only STT/직접입력 이력)   [옵셔널]
     ├─ PlanEvent(plan_event_id)      (계획 create/revise/cancel)       [옵셔널]
     └─ Annotation / PlanActionLink   (평가자·사후 실행 연결 전용)       [비노출]
```

---

## 5. 2-프로세스 런타임 & 안전·개인정보 경계

```text
[CPU I/O Owner (torch-free)]
  capture / raw-input / (opt) audio -> bounded rings -> ObservationAssembler
  priority STOP / user takeover / intent lease -> executor -> ExecutionReceipt
  async recorder / encoder queue (critical path와 분리)
       ↕ shared-memory uint8 slots (generation/pin 검증) + 소형 제어 메시지
[GPU Policy Process]
  ObservationBundle -> adapter / model -> relative ActionProposal
```

- **책임 분리**: I/O Owner는 `torch`/CUDA 모델을 절대 import하지 않는다(단, DXGI 캡처나 FFmpeg 인코더 헬퍼는 필요 시 별도 OS 자원/서브프로세스로 동작할 수 있음).
- **비차단 안전 경로**: Parquet flush나 MP4 인코딩이 긴급 정지(STOP)나 사용자 개입(takeover)을 지연시키면 안 된다.
- **권한·소유 상태**: `owned` 키/버튼과 사용자 물리 입력(`foreign`)을 분리해 사용자 입력을 임의로 release하지 않는다. 포커스 이탈·창 소멸·화면 잠금·사용자 개입 시 이전 정책 suffix를 즉시 폐기한다.
- **개인정보 (저장 전 차단)**: v0.1 실캡처 단계에서는 **사용자가 선택한 로컬 샌드박스 창만** 허용하며, 포커스가 밖으로 나가면 즉시 수집을 중지한다.

---

## 6. 저장소 경계 (`leGamer` ↔ `H-nets`)

| 책임 | 최종 소유 |
|---|---|
| 좌표/시간 프로필, 순수 행동 `codec`/스키마, `VirtualExecutor`/Handover | `leGamer` core (`torch`-free) |
| Recorder, MP4/Parquet Dataset, `ObservationAssembler`, `ReplayEnv`, Evaluator | `leGamer` |
| 합성 UI 상태전이·오라클 (`SyntheticUIEnv`) | `leGamer` envs (렌더러 adapter 분리) |
| Vision/Action/Audio H-Net, 중앙 LM, `MultimodalSession`, `PlatonSlotFusion` | `H-nets` |
| `H-nets` 전용 Tensor adapter 및 학습 엔트리포인트 | 선택적 통합 플러그인 (`leGamer` 기본 import 금지) |

- 이식 시 양쪽에 수정 가능한 복사본을 두지 않는다. `leGamer`가 단일 구현을 소유하고 `H-nets` 기존 경로에는 얇은 re-export만 남긴다.

---

## 7. v0.1 최소 실행 순서 (4단계)

1. **Step 1 — 순수 계약 & Synthetic UI `record → replay`**
   - 프로필/시간/원시 이벤트/실행 영수증/프레임 맵을 한 에피소드로 저장.
   - **완료 기준**: click/toggle/drag 녹화를 replay했을 때 상태전이·순서·과제 효과가 100% 일치하고, 오라클 정보가 policy 입력에 전혀 노출되지 않음.
2. **Step 2 — 로컬 Dataset 시간창 + `H-nets` Adapter + 첫 BC 파일럿**
   - 4프레임 + 미래 `H`행동 창, 경계 마스크, train-only 통계, split 분리.
   - **완료 기준**: 녹화 샘플과 live 관측이 동일한 전처리/정렬을 통과하고, 6GB VRAM에서 `SyntheticUI` 첫 학습 기반 폐루프 성공률을 보고.
3. **Step 3 — Windows 선택 창 녹화만 연결 (Read-Only)**
   - 입력 주입 없이 선택 창 영상 + 커서 + 원시 이벤트 수집.
   - **완료 기준**: 포커스 이탈 시 수집 중지, clock/drop 기록, 강제 종료 후 마지막 완료 세그먼트 복구 성공.
4. **Step 4 — 제한된 로컬 앱 실제 실행 평가 (Opt-In)**
   - 명시적 동의 후 STOP / takeover / intent lease / owned release 실전 검증.
   - FPS `game_raw_counts` 프로필과 오디오 수집은 이후 별도 마일스톤으로 진행.
