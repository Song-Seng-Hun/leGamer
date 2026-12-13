# 녹화 전체 비용 측정

현재 로컬 UI 데이터는 action-v2 / motion-range 768 형식이다. 이 데이터 폴더에 이어 녹화하려면 녹화기 종료 후 다음처럼 실행하고, 평소처럼 움직이는 게임을 약1분 녹화한 뒤 저장한다.

```powershell
& 'E:\dev\leGamer\.venv\Scripts\pythonw.exe' 'E:\dev\leGamer\scripts\legamer_tray.py' --action-format action-v2 --motion-range 768 --profile-recording
```

기존 트레이가 실행 중이면 단일 인스턴스 보호로 새 실행이 거절된다. 먼저 현재 녹화를 저장하고 트레이 메뉴에서 종료한다. 측정 실행도 기존 설정의 마이크·입력 수집 선택을 따른다. 새 녹화를 자동 시작하지 않는다.

결과는 해당 게임 데이터 폴더의 `performance/<session_id>.json`에 저장된다. 세그먼트 저장 완료 후 중간 결과, 정지/저장 완료 후 `complete: true` 최종 결과가 남는다. 원본 화면/오디오/키 내용은 성능 보고서에 들어가지 않는다. 기본 실행에서는 측정이 꺼져 있다. 필요하면 환경변수 `LEGAMER_CAPTURE_PROFILE=1`로 같은 경로를 켤 수 있다.

## 읽는 방법

- `poll_total`: 캡처 호출·입력 관측·프레임 기록·동기 세그먼트 처리까지 포함한 세션 poll 시간. Qt UI 갱신과 타이머 대기 자체는 포함하지 않는다.
- `io_tick_total`: 실제 트레이 I/O 타이머 콜백 전체(controller poll 및 상태 발행 포함). GUI 스레드의 페인트나 타이머 호출 전 대기는 포함하지 않는다. 타이머 지연은 poll_interval과 실제 FPS로 함께 본다.
- `poll_interval`, `admitted_fps`, `drop_count`: 실제 poll 간격, 세션 중 일시정지를 포함한 저장 승인 FPS, 누락 수. 캡처 구간 길이는 첫/마지막 poll과 명목50ms 끝 간격으로 계산한다.
- `capture_backend.fresh/cached/gdi`: 새 표면 처리/캐시 재사용/GDI 대체 경로. `source_hw`는 마지막 원본 영역 크기다.
- `dxgi_acquire`, `source_snapshot_copy`, `wgc_callback_copy`: CPU에서 관측한 취득/원본 복사 시간. WGC 콜백은 poll과 별도로 동작한다. GPU 캡처/화면 표시 지연을 직접 측정하는 값이 아니다.
- `crop_color_total`, `color_convert`, `black_check`, `resize_filter`, `letterbox_canvas`, `canvas_chw_copy`, `output_copy`: 전처리와 출력 복사. GDI에서는 하위 세부 타이머 일부가 없고 capture_backend.gdi 및 letterbox 시간이 기록된다.
- `frame_record_total`, `spool_format`, `spool_write`, `frame_hash`: 저장 포맷 변환·쓰기·해시. OS 파일 캐시 쓰기 시간이며, 해당 프레임의 영구 디스크 반영 시간과 같지 않다.
- `seal_queue_wait`, `queue_max`, `seal_worker_total`: 제한된 저장 큐의 대기와 작업 시간. 큐에 계속 일이 쌓이면 평균 캡처 시간이 낮아도 저장 병목이다.
- `video_encode`, `video_decode_read`, `quality_verify`, `parquet_write`, `asset_hash`, `audio_encode`, `game_audio_finalize`: FFmpeg 실행 대기·디코드 파이프 읽기·검증·테이블/해시·마이크 또는 게임 오디오 인코딩. 실제 게임 오디오 저장 워커에도 해당 세션의 측정을 전달한다. 게임 소리 저장이 늦게 끝나면 그 시점에 보고서가 갱신된다. `complete`는 캡처 세션 종료 표시이며, 게임 오디오 저장 완료 여부는 기존 트레이의 저장 상태도 확인한다.

각 단계에 누적 count/mean/max와 최근 최대12000개 표본의 p50/p95가 있다. 기본20Hz 단계라면 약10분 창이다. 단계 호출 빈도에 따라 시간 창이 달라진다. 중첩 단계와 캡처/워커/콜백은 겹치므로 전부 더하지 않는다. `seal_worker_total`은 중간 보고서보다 마지막 `complete: true` 결과를 확인한다.

CPU는 메인 녹화기 프로세스의 평균이며 100%가 CPU 코어1개다. FFmpeg 자식 프로세스와 게임 CPU는 포함하지 않는다. Windows 메모리는 시작/보고 시점 working set 및 **프로세스 시작 이후** peak다. 최종 elapsed는 저장 마무리까지 포함한다. 측정 코드의 오버헤드도 수치에 포함되며 Rust4ms 목표나 실제 게임 성능 개선을 미리 보장하지 않는다.

첫 `complete: true` 시 elapsed·CPU 평균을 고정한다. 이후 게임 소리 저장이 끝나면 단계 통계와 보고 시점 메모리는 갱신되지만, 유휴 트레이 시간이 캡처 종료 CPU 평균을 낮추지 않는다. 표본은 잠깐 잠금으로 복사하고 정렬/파일 쓰기는 캡처용 잠금 밖에서 처리한다.

측정 파일 저장 실패는 경고하며 영상 저장은 계속한다. 강제 종료 시 마지막 중간 보고서만 있을 수 있다. 녹화 데이터 형식·픽셀·해시·허용 조건을 바꾸지 않는 진단 기능이다.


측정 옵션은 데이터 형식을 바꾸지 않는다. 다른 형식/범위로 운영하는 데이터는
기존 실행 명령의 `--action-format`·`--motion-range`·출력 경로를 그대로 유지하고
`--profile-recording`만 추가한다. 형식 없는 예전 측정 예시는 CLI 기본 v1과 기존
v2 데이터가 충돌할 수 있었다. 스키마 오류를 무시하거나 meta/info.json을 수정하지
않는다. 기존 트레이가 남아 있으면 새 옵션은 기존 앱에 전달되지 않는다.


## 시작 지연 계측

앱의 준비 중 표시는 인메모리 변환/Parquet·FFmpeg 기능 확인·알림음 생성 등의
사전 준비를 뜻한다. 이 과정에서 화면 캡처·입력 훅·마이크 녹음은 시작하지 않는다.
준비 완료 후 녹화를 켠다. GUI 기본0.5초 대기는 제거했고, 시작 알림음이 끝난 뒤
마이크를 여는 순서는 유지한다. 기존 API의 명시적 지연 지정은 계속 지원한다.
`record_start`는 I/O 시작 처리 시간, `start_to_first_frame`은 그 처리 진입부터
첫 저장 프레임까지다. Qt 명령 큐에 도착하기 전 GUI 대기는 포함하지 않는다.
드라이버/오디오 장치 열기와 시작음 시간은 여전히 포함된다. FFmpeg 성공 검사는
실행 파일 identity/size/mtime/ctime/mode가 같은 동안만 재사용하며 실패는 캐시하지 않는다.
화질 검사는 모든 프레임에 대해 동일한30dB/무손실 기준과 해시를 계속 적용한다.
