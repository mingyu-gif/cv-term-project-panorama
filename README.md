# 2026-2 Computer Vision Term Project — 직접 구현 파노라마 파이프라인

스마트폰 영상에서 추출한 프레임으로 파노라마를 만들고, 각 단계의 선택지를 비교 실험(E1a–E9)한다.
검출(Harris, SIFT) · 기술(SIFT descriptor) · 매칭(ratio test) · DLT + RANSAC · chaining · warping ·
blending을 **모두 NumPy로 직접 구현**했다. OpenCV는 과제가 허용한 영상/이미지 입출력, 색 변환, 그리기에만
쓴다(`python tools/check_forbidden_api.py`로 검사).

> 기준: `Computer Vision - Term Project(1).pdf`. baseline 구현은 강의노트(6강 Feature Descriptors, 7강 Panorama)를
> 따르며, 슬라이드별 대조표와 강의 범위 밖 요소 목록, 지표 정의는 [ASSUMPTIONS.md](ASSUMPTIONS.md)에 있다.
> 제공 파일 `extract_frames.py`, `test_pairs.py`는 **수정하지 않고** 그대로 호출/import한다(md5는 `--self-test`가 확인).
> 과제 요구사항별 구현·결과 위치와 검토 체크리스트: [REVIEW_CHECKLIST.md](REVIEW_CHECKLIST.md)

---

## 1. 설치

Python 3.9 이상. 필요한 패키지는 numpy, opencv-python, matplotlib 세 개뿐이다.

**Linux / macOS**
```bash
cd CV
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
**Windows (PowerShell)**
```powershell
cd CV
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
**ffmpeg** (선택): iPhone HEVC `.mov`가 열리지 않을 때만 필요(`--ffmpeg`).
Ubuntu `sudo apt install ffmpeg` · conda `conda install -c conda-forge ffmpeg` · Windows `winget install ffmpeg`.
설치하지 않으려면 영상을 H.264 mp4로 변환해서 넣어도 된다.

## 2. 촬영 전 검증 (지금 바로 실행 가능)

```bash
python main.py --self-test        # 제공 파일 무결성 + test_pairs self-check + extract_frames --help
                                  # + 금지 API 검사 + 단위/통합 테스트 전체
python main.py --synthetic-demo   # 합성 프레임 3장으로 전체 파이프라인 → results/synthetic_demo/
python tools/make_synthetic_workspace.py                  # 합성 영상 2개 → extract_frames.py → 합성 check point
python main.py --workspace synthetic_workspace --all-experiments   # E1a–E9 + baseline 전체 리허설
python tools/verify_synthetic_ground_truth.py             # 합성 정답과 비교
```
**합성 데이터의 결과는 과제 결과가 아니다.** 모든 합성 출력에는 `SYNTHETIC DATA` 경고가 찍히며,
실제 데이터 폴더(`data/`, `results/`)와 분리된 `synthetic_workspace/`에 저장된다.

## 3. 촬영 (과제 2.1) — 체크리스트

- [ ] 메인(1×) 렌즈, **가로**, 4K 또는 1080p, **30 fps**, **노출·초점 고정(AE/AF lock)**, 촬영 중 렌즈/줌 변경 금지
- [ ] **Set 1**: 한 자리에서 한 방향으로 천천히(**10°/s 미만**) 총 **60–80°** 회전
- [ ] **Set 2**: 같은 장면에서 옆으로 **2–3 m** 걸으며, **1 m 이내 물체**가 계속 화면에 보이게
- [ ] 휴대폰 내장 파노라마 모드 사용 금지
- [ ] 기종, 해상도, 흔들림 보정(stabilization) 켬/끔을 [logs/capture_record.md](logs/capture_record.md)에 기록
- [ ] `extract_frames.py`/`--check-capture` 경고가 나오면 재촬영 (각도·속도는 가정 화각 기반 **추정치**)

## 4. 영상을 넣는 위치

```
data/videos/set1/<아무이름>.mp4 또는 .mov     ← Set 1 (회전)
data/videos/set2/<아무이름>.mp4 또는 .mov     ← Set 2 (옆으로 걷기)
```
폴더마다 영상 **하나**만 둔다(또는 `data/videos/set1.mp4`, `data/videos/set2.mov`). 다른 위치의 파일은
`--set1-video PATH --set2-video PATH`로 지정. GitHub 100 MB 제한을 넘으면 원본 영상은 클라우드 링크로 제출.

## 5. 촬영 후 실행 순서 (정확한 명령)

```bash
# 0) 환경 확인
python main.py --self-test

# 1) 프레임 추출: extract_frames.py를 6번 호출 (각각 별도 -o 폴더)
python main.py --prepare-videos                  # HEVC가 안 열리면: --ffmpeg   화각을 알면: --hfov 69
#    data/frames/set1_default  (--set 1 --overlap 0.6)   ← baseline, E1a–E6, E8
#    data/frames/set1_every5|15|30|60 (--set 1 --every N) ← E7
#    data/frames/set2_default  (--set 2)                 ← E9
#    + 각 폴더의 summary.json, manifest.csv, capture_check.json (60–80° 기준 재검사)
python main.py --check-capture                   # 검사 결과 다시 보기 (경고 시 재촬영 판단)
#    Set 2가 2장만 남고 근거리 물체가 두 장에 함께 보이지 않으면:
#    python main.py --prepare-videos --only set2_default --set2-overlap 0.9

# 2) 수동 check point (본인이 직접 클릭 — 매칭 결과에서 가져오면 안 됨)
python main.py --annotate --frames set1_default          # 인접 쌍마다 5점 → data/checkpoints/set1_default.json
python main.py --annotate --frames set1_every60          # E7 anchor 쌍마다 5점(이상) → set1_every60.json
python main.py --validate-checkpoints --frames set1_default   # 검사 + 확인용 overlay 이미지
python main.py --validate-checkpoints --frames set1_every60
python main.py --annotate --frames set2_default --mode nearfar   # (선택) E9 근거리/원거리 점

# 3) 예측 작성: logs/predictions.md 의 각 실험 칸 (TODO-PREDICTION 표시 삭제) — 실험 실행 전에!
python main.py --status                          # 영상/프레임/check point/예측/결과 준비 상태

# 4) 실험 (하나씩 또는 전부)
python main.py --e1a
python main.py --e1b                             # experiments/e1b.json 에 관찰한 실패(observed_failure) 기록
python main.py --freeze-descriptor               # E1b 결과의 SIFT 버전을 E2–E9 기본값으로 고정
python main.py --e2   # ... --e3 --e4 --e5 --e6 --e7 --e8 --e9
python main.py --baseline                        # 최종 Set 1 파노라마
python tools/build_report.py                     # report/report.md -> report/report_CV.pdf (쪽수 표시)
# 또는 한 번에 (예측 미작성 시 중단, 강제 실행은 --force):
python main.py --all-experiments                 # E1a → … → E9 → baseline
```

### 수동 check point 표시 (GUI)
- 왼쪽(frame i)에서 한 점 클릭 → 오른쪽(frame i+1)에서 **같은 물리적 지점** 클릭 = 한 쌍. 쌍마다 5개 이상.
- 창문 모서리, 간판 글자 끝처럼 뚜렷한 곳을 **겹침 영역 전체에 고르게**(한 줄 위에 3개 이상 두지 말 것).
- `n`/`p` 다음/이전 쌍 · `u` 되돌리기 · 점을 드래그해 이동 · 오른쪽 클릭 삭제 · `s` 저장 · `q` 저장 후 종료.
  툴바 돋보기로 확대한 뒤(확대/이동 모드에서는 클릭이 무시됨) 모드를 끄고 클릭하면 정밀하다.
- 좌표는 **추출된 프레임**(`frame_000.jpg` …) 픽셀 기준으로 저장된다: `{"0-1": [[x, y, x', y'], ...], ...}`.
- GUI가 없으면 `python main.py --annotate --frames set1_default --export-sheets` → 쌍별 이미지와 빈 JSON
  템플릿이 생성되고, 아무 이미지 뷰어로 좌표를 읽어 채운 뒤 `--validate-checkpoints`.
- E7 anchor(`set1_every60`)는 점이 많을수록 기준 사슬이 정확해진다(5개 이상, 가능하면 8–10개 권장).

## 6. 실험별 명령과 출력

| 플래그 | 내용 | 필요한 데이터 | 출력 폴더 |
|---|---|---|---|
| `--e1a` | Harris(고정 스케일) vs SIFT detector, 같은 descriptor/matcher. 축소 1.5/2/3×(정답: `test_pairs`) + 인접 프레임(수동 점 기반 **근사** 판정) | set1_default, check point | `results/E1a/` |
| `--e1b` | 강의 기본 SIFT → 개선 하나씩 추가(전/후) → ablation, 축소 1.5/2/3× + 회전 15/30/90°. 기본 후보 11개 중 10개는 Lowe(2004), scale_window는 VLFeat | set1_default | `results/E1b/` |
| `--e2` | ratio off/0.6/0.75/0.9: 매칭 수, inlier 비율, 필요 반복 수(이론 식 + 측정) | set1_default | `results/E2/` |
| `--e3` | 4점 모델 vs 전체 인라이어 refit × 정규화 on/off: 수동 5점 재투영 오차 | set1_default, check point | `results/E3/` |
| `--e4` | 반복 20/100/500 × τ 1/3/10 px, 각 10회(같은 seed): 인라이어, 분산 | set1_default | `results/E4/` |
| `--e5` | forward/inverse × nearest/bilinear: hole 수 + 확대 그림 | set1_default | `results/E5/` |
| `--e6` | band 0/10/50/200 px/whole: seam·ghosting 지표 + 확대 crop | set1_default | `results/E6/` |
| `--e7` | every 5/15/30/60: pair별 inlier, 마지막 프레임 누적 오차(주석 기반 추정) | set1_every*, anchor check point | `results/E7/` |
| `--e8` | 기준 프레임 first vs middle: 끝 프레임 면적 늘어남, canvas 크기 | set1_default | `results/E8/` |
| `--e9` | Set 2: 어디서/어떻게 깨지는지(인라이어 분포, 두 번째 평면, 겹침 차이) | set2_default | `results/E9/` |
| `--baseline` | 최종 파노라마 + pairwise/chained H | set1_default | `results/baseline/` |

모든 실험 폴더에 자동 저장: `config_used.json`(설정·seed), `environment.json`(버전·명령·소스 해시),
`table_*.md/.csv`(표), `fig_*.png`(그림), `raw_*`(원본 수치), `notes.md`(측정 요약 + 사용자가 쓸 해석 칸),
`status.json`(`complete` / `partial` / `missing_data` / `error`와 필요한 사용자 작업).
수동 데이터가 없으면 해당 측정은 `requires_manual_annotation`으로 남고 숫자를 만들지 않는다.
실험별 설정은 `experiments/<이름>.json`, 파이프라인 기본값은 `config/pipeline.json`.

## 7. 구현 구조 (과제: one function per step)

| 단계 | 함수 | 파일 |
|---|---|---|
| Detection | `harris_detect`, `sift_detect` (`build_scale_space`, `find_dog_extrema`) | [src/detection.py](src/detection.py) |
| Description | `sift_describe` (`assign_orientations`, 128-D 기술) | [src/description.py](src/description.py) |
| Matching | `match_descriptors` (NN + ratio, 청크) | [src/matching.py](src/matching.py) |
| Homography | `dlt`, `ransac_homography`, `required_iterations` | [src/homography.py](src/homography.py) |
| Chaining | `chain_to_reference`, `chain_between` | [src/chaining.py](src/chaining.py) |
| Warping | `inverse_warp`, `forward_warp`, `compute_canvas`, `count_holes` | [src/warping.py](src/warping.py) |
| Blending | `composite`, `blend_pair`, `band_alpha`, `blend_metrics` | [src/blending.py](src/blending.py) |
| 파이프라인 | `stitch`, `pairwise_homographies`, 특징 캐시 | [src/pipeline.py](src/pipeline.py) |
| 실험 | E1a–E9, baseline | [src/experiments/](src/experiments/) |
| E1b 개선 후보·출처 | `IMPROVEMENTS` | [src/sift_variants.py](src/sift_variants.py) |

```
CV/
├─ Computer Vision - Term Project(1).pdf, extract_frames.py, test_pairs.py   (제공, 수정 금지)
├─ main.py  README.md  requirements.txt  ASSUMPTIONS.md
├─ config/pipeline.json            파이프라인 기본값 (E1b 후 --freeze-descriptor로 SIFT 버전 고정)
├─ experiments/*.json              실험별 설정 (seed, 조건, E1b 관찰 기록)
├─ src/                            직접 구현 (NumPy)
├─ tools/                          annotate_checkpoints, check_capture, check_forbidden_api,
│                                  make_synthetic_workspace, verify_synthetic_ground_truth
├─ tests/                          단위·통합 테스트 (tests/crosscheck/ = OpenCV와의 교차 검증 전용)
├─ data/videos/{set1,set2}/        원본 영상 (사용자)
├─ data/frames/<set>/              extract_frames.py 출력 (frame_*.jpg, summary.json, manifest.csv)
├─ data/checkpoints/*.json         수동 check point (사용자)
├─ results/<E…>/                   실험 결과
├─ logs/                           predictions.md, development_log.md, ai_usage.md, capture_record.md
└─ report/REPORT_TEMPLATE.md       10쪽 이하 보고서 목차·자리표시자
```

## 8. 최종 제출 체크리스트 (과제 3·4절)

- [ ] **보고서 PDF 10쪽 이하**: 촬영 설정, 파이프라인 개요, 실험, 결과 분석, 날짜별 실패/수정 기록, AI 사용 기록 ([report/REPORT_TEMPLATE.md](report/REPORT_TEMPLATE.md))
- [ ] 촬영 설정: **기종 · 해상도 · 흔들림 보정 여부** (+ fps, 노출/초점 고정)
- [ ] 실험 **E1a–E9 각각 그림 최소 1개 + 표 최소 1개**(본인 데이터), 실행 전 **예측**과 해석
- [ ] 분석 다섯 질문: ① 단계별 최선의 선택과 이유 ② 강의 예측과 다른 점과 원인 ③ 강의 밖에서 필요했던 것
      (증상 → 추가한 것 → 출처 → 제거 시 변화) ④ Set 2가 실패하는 이유와 위반한 호모그래피 가정
      ⑤ 평면 파노라마가 만족스러운가, 휴대폰은 무엇을 다르게 하는가, 다음에 시도할 것
- [ ] E1b: 개선마다 동기가 된 실패, 출처 인용, 전/후 correct matches·precision, ablation, 효과 없던 시도
- [ ] AI 사용: 무엇을 물었는지, 무엇을 유지/수정했는지와 이유, **본인이 찾은 AI 오류 1개 이상** ([logs/ai_usage.md](logs/ai_usage.md))
- [ ] **GitHub 저장소 링크**, README, requirements.txt, 실험마다 한 개의 명령 플래그로 재현
- [ ] 데이터: **원본 영상**(100 MB 초과 시 클라우드 링크), **추출 프레임 + summary.json**, **모든 실험 통계**,
      **check point JSON**, **최종 파노라마**
- [ ] 보고서의 모든 숫자가 제출 코드와 통계 파일에서 재현되는지 (`results/*/raw_*`, `table_*.csv`)
- [ ] 남의 코드를 참고했다면 출처 표기 / 사용한 기법은 설명할 수 있어야 함
- [ ] 합성 데이터 결과를 실험 결과로 쓰지 않았는지

## 9. 알아 둘 점

- `--all-experiments`는 현재 `config/pipeline.json`의 SIFT 버전으로 E2–E9를 돌린다. 의도한 순서는
  `--e1a` → `--e1b` → (`experiments/e1b.json`에 관찰 기록, 필요하면 `keep` 수정) → `--freeze-descriptor` →
  나머지. `--status`와 pre-flight가 고정 여부를 알려 준다(고정 후 `--all-experiments`를 다시 돌려도 특징
  캐시 덕분에 E1a/E1b는 빨리 끝난다).
- 키포인트가 프레임당 수백 개 이하로 적으면(하늘·벽이 많은 장면) `config/pipeline.json`의
  `sift.contrast_threshold`를 0.01 정도로 낮춰 볼 수 있다. 바꾸면 이유를 개발 기록에 남길 것.
  (참고: 자연 사진 1280×720 기준 baseline SIFT ≈ 0.2 s, 키포인트 약 1000개; 모든 E1b 개선 ≈ 0.9 s, 최대 ≈ 330 MB.)

- 특징은 `results/_cache/`에 캐시된다(영상 내용·설정·소스 코드가 바뀌면 자동 재계산). 지워도 된다.
- 기준 프레임 `first`로 60–80°를 펼치면 끝 프레임이 기준 평면 뒤로 넘어가 canvas가 무한해질 수 있다.
  이 경우 `canvas.max_side`(12000 px)로 잘라 그리고 표에 `unbounded`/`clipped`로 기록한다(E8).
- 테스트만 따로: `python -m unittest discover -s tests -t .` (pytest가 있으면 `python -m pytest tests`).
