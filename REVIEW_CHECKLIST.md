# 검토 체크리스트 — 과제 요구사항 ↔ 작업물

과제 PDF의 요구사항을 **나온 순서대로** 모두 적고, 각 항목마다 PDF 위치(쪽·절)와 원문, 작업물 링크, 확인 방법을
붙였다. 링크는 VSCode에서 클릭하면 해당 파일의 해당 줄로 이동한다(줄 번호는 `python tools/build_review_checklist.py`가
실제 파일에서 찾아 넣음). 과제 PDF: [Computer Vision - Term Project(1).pdf](<Computer Vision - Term Project(1).pdf>) — 3쪽.

**상태 표시**: ✅ 충족 · ⚠️ 충족했지만 본인 확인·판단이 필요 · ⬜ 아직 안 됨. 확인을 마친 항목은 `[ ]`를 `[x]`로 바꾸면 된다.

**한 번에 전체 확인하는 명령**
```bash
python main.py --self-test        # 제공 파일 무결성 + test_pairs self-check + 금지 API 검사 + 단위·통합 테스트
python main.py --status           # 영상·프레임·check point·예측·실험 결과 준비 상태
python main.py --all-experiments  # E1a–E9 + 최종 파노라마 재실행 (약 3분, 결과는 results/)
python tools/build_report.py      # report/report.md → report/report.pdf (쪽수 출력)
```

최근 확인 결과: [results/self_test/report.md](results/self_test/report.md)

## 1. Overview (PDF 1쪽)

### 1. 직접 찍은 영상으로 파노라마, 단계별 선택을 비교·설명
- [ ] **✅** · PDF 1쪽, §1 Overview
  > "build a panorama from a video you shoot with your own smartphone … compare the choices available at each step on your own data and to explain, with the concepts from the lectures, why one choice works better than another."
  - 구현: [파이프라인 `stitch`](src/pipeline.py#L206) · [실행 진입점 `main.py`](main.py#L229)
  - 결과·근거: [최종 파노라마](results/baseline/panorama.png) · [보고서 §3 실험](report/report.md#L36) · [보고서 §4 분석](report/report.md#L192)

## 2.1 Capturing the Video (PDF 1쪽)

### 2.1-a. 촬영 조건: 메인 1×, 가로, 4K/1080p, 30 fps, 노출·초점 고정
- [ ] **✅** · PDF 1쪽, §2.1 첫 문단
  > "Use the main (1×) lens in landscape orientation at 4K (or 1080p) & 30 fps, with exposure and focus locked."
  - 결과·근거: [촬영 기록](logs/capture_record.md#L9) · [보고서 §1](report/report.md#L10) · [Set 1 summary.json](data/frames/set1_default/summary.json) · [capture_check.json](data/frames/set1_default/capture_check.json)
  - 확인 방법: `python main.py --check-capture` (해상도·fps·방향은 파일에서 자동 확인, 렌즈·노출 고정은 촬영자 기록)

### 2.1-b. Set 1: 제자리, 한 방향, 10°/s 미만, 총 60–80°
- [ ] **✅** · PDF 1쪽, §2.1 Set 1
  > "Standing in one place, rotate the camera slowly (under 10° per second) in one direction over a total sweep of 60–80°."
  - 구현: [60–80° 재검사 (extract_frames.py는 40–90°만 경고)](src/capture.py#L27)
  - 결과·근거: [영상 IMG_3659.MOV](data/videos/set1/IMG_3659.MOV) · [추정 78°, 속도](logs/capture_record.md#L19)
  - 메모: 각도·속도는 화각 70° 가정의 추정치. 78°는 범위 안이지만 상한에 가까움

### 2.1-c. Set 2: 같은 장면, 옆으로 2–3 m, 1 m 이내 물체
- [ ] **✅** · PDF 1쪽, §2.1 Set 2
  > "Record the same scene while walking 2–3 m sideways, with an object within 1 m in view. This set is meant to break the pipeline."
  - 결과·근거: [영상 IMG_3660.MOV](data/videos/set2/IMG_3660.MOV) · [추출 프레임 3장](data/frames/set2_default) · [걸은 거리 기록](logs/capture_record.md#L17)
  - 메모: 걸은 거리(약 2–3 m)는 촬영자 추정

### 2.1-d. `extract_frames.py`로 추출, 경고 시 재촬영
- [ ] **✅** · PDF 1쪽, §2.1 마지막 문단
  > "Extract frames with the provided script extract_frames.py. It reports your panning speed, sweep angle, and blur, and warns you when the footage falls outside the protocol. Re-shoot when it does."
  - 구현: [제공 스크립트를 그대로 호출 (수정 안 함)](src/prepare.py#L44) · [프레임 세트별 옵션](src/config.py#L14)
  - 결과·근거: [추출 결과 data/frames/](data/frames) · [prepare_report.json](data/frames/prepare_report.json) · [경고 없음 → 재촬영 안 함](logs/capture_record.md#L22)
  - 확인 방법: `md5sum extract_frames.py test_pairs.py` = [기록된 원본 md5](tools/provided_files.json#L3)

## 2.2 Building the Pipeline (PDF 1–2쪽)

### 2.2-a. NumPy 구현, 인접 쌍마다 H, 모든 프레임을 한 좌표계로
- [ ] **✅** · PDF 1쪽, §2.2 첫 문단
  > "Implement the following steps in NumPy. Estimate a homography for each adjacent pair of frames, then bring all frames into a single coordinate system."
  - 구현: [인접 쌍 H `pairwise_homographies`](src/pipeline.py#L183) · [한 좌표계로 `stitch`](src/pipeline.py#L206)
  - 결과·근거: [pairwise_H.json](results/baseline/pairwise_H.json) · [chained_H.json](results/baseline/chained_H.json)

### 2.2-b. Detection: 직접 구현한 Harris와 SIFT 검출기
- [ ] **✅** · PDF 1쪽, §2.2 Detection
  > "Harris and the SIFT key-point detector, both your own implementation. For SIFT, build a Gaussian scale space over at least two octaves, take differences of Gaussians, and keep the 26-neighbor extrema above a contrast threshold."
  - 구현: [`harris_response` (Sobel, 2차 모멘트, R)](src/detection.py#L331) · [`harris_detect` (임계값, NMS)](src/detection.py#L340) · [`build_scale_space` (≥ 2 옥타브 강제, DoG)](src/detection.py#L118) · [2 옥타브 강제 줄](src/detection.py#L135) · [`find_dog_extrema` (26 이웃, 대비 임계값)](src/detection.py#L161) · [`sift_detect`](src/detection.py#L275)
  - 결과·근거: [강의노트 대조표](ASSUMPTIONS.md#L7) · [26-이웃 brute-force 대조 테스트](tests/test_detection.py#L57)
  - 확인 방법: `python -m unittest tests.test_detection`

### 2.2-c. Description: 36-bin 주방향, 회전한 16×16 창, 4×4×8, 단위 길이 정규화
- [ ] **✅** · PDF 1쪽, §2.2 Description
  > "a dominant orientation from a 36-bin gradient histogram, a 16×16 window turned to that orientation, 4×4 cells of 8-bin histograms, normalized to unit length"
  - 구현: [36-bin, 16×16 창 (강의 기본형)](src/description.py#L41) · [주방향 = peak bin](src/description.py#L85) · [회전한 16×16 창, 4×4×8](src/description.py#L139) · [단위 길이 정규화](src/description.py#L192) · [`sift_describe`](src/description.py#L208)
  - 결과·근거: [강의노트 6강 s86–91 대조](ASSUMPTIONS.md#L14) · [128차원·단위 길이 테스트](tests/test_description.py#L11) · [90° 회전 불변 테스트](tests/test_description.py#L37)

### 2.2-d. Matching: 최근접 이웃 + ratio test
- [ ] **✅** · PDF 1쪽, §2.2 Matching
  > "nearest neighbor with the ratio test"
  - 구현: [`match_descriptors`](src/matching.py#L28)
  - 결과·근거: [ratio test 예시 테스트](tests/test_matching.py#L22)

### 2.2-e. Homography: RANSAC 안의 DLT (Ah = 0)
- [ ] **✅** · PDF 1쪽, §2.2 Homography
  > "the direct linear transform (Aℎ = 0) inside RANSAC"
  - 구현: [A 행렬](src/homography.py#L88) · [AᵀA 최소 고유벡터 (강의 7강 s41)](src/homography.py#L103) · [`dlt`](src/homography.py#L112) · [`ransac_homography`](src/homography.py#L236)
  - 결과·근거: [정답 H 복원 테스트](tests/test_homography.py#L14) · [30 % 아웃라이어 RANSAC 테스트](tests/test_homography.py#L81)

### 2.2-f. Chaining: 기준 프레임 선택, 인접 H 곱으로 모든 프레임 매핑
- [ ] **✅** · PDF 1쪽, §2.2 Chaining
  > "choose a reference frame and multiply the pairwise homographies so that every frame maps into it"
  - 구현: [`resolve_reference`](src/chaining.py#L13) · [`chain_to_reference`](src/chaining.py#L30)
  - 결과·근거: [방향 테스트 (first/middle)](tests/test_chaining_warping.py#L19) · [chained_H.json](results/baseline/chained_H.json)

### 2.2-g. Warping: inverse + bilinear, 비교용 forward
- [ ] **✅** · PDF 1쪽, §2.2 Warping
  > "inverse warping with bilinear interpolation; also implement forward warping for comparison"
  - 구현: [`inverse_warp`](src/warping.py#L179) · [bilinear 보간](src/imgproc.py#L114) · [`forward_warp` (nearest·bilinear splatting)](src/warping.py#L206)
  - 결과·근거: [확대 시 forward만 hole 테스트](tests/test_chaining_warping.py#L102)

### 2.2-h. Blending: 겹침 영역의 α map
- [ ] **✅** · PDF 1쪽, §2.2 Blending
  > "an α map over the overlapping region"
  - 구현: [`band_alpha` (α map)](src/blending.py#L32) · [`blend_pair`](src/blending.py#L92) · [순차 합성 `composite`](src/blending.py#L112)
  - 결과·근거: [band 0/10/50/200/whole 테스트](tests/test_blending.py#L31)

### 2.2-i. 라이브러리 제한 (I/O, 색 변환, 그리기, numpy.linalg만)
- [ ] **✅** · PDF 2쪽, §2.2 Libraries
  > "Libraries may be used only for image and video I/O, color conversion, drawing, and linear algebra (numpy.linalg). Functions that replace an entire step (e.g., cv2.findHomography, cv2.warpPerspective, cv2.BFMatcher, cv2.Stitcher) are not allowed, except to cross-check your own result."
  - 구현: [허용 목록 검사 도구](tools/check_forbidden_api.py#L15)
  - 결과·근거: [교차 검증 전용 폴더 (파이프라인에서 분리)](tests/crosscheck/test_opencv_crosscheck.py#L1)
  - 확인 방법: `python tools/check_forbidden_api.py` → 위반 0건

### 2.2-j. 기준 프레임 선택 (2장 초과는 강의 밖)
- [ ] **✅** · PDF 2쪽, §2.2 두 번째 문단
  > "The lectures covered only the two-image case. Which frame to use as the reference is left for you to decide."
  - 구현: [설정 `reference`](config/pipeline.json#L41)
  - 결과·근거: [E8 first vs middle](report/report.md#L167) · [결정 근거 (보고서 §2 최종 설정)](report/report.md#L32)

### 2.2-k. 힌트: A의 열 스케일(정규화), best sample ≠ best homography(refit)
- [ ] **✅** · PDF 2쪽, §2.2 Two hints
  > "when solving A h = 0, consider what pixel coordinates in the hundreds do to the scale of the columns of A; and remember that the four matches chosen by RANSAC are the best sample, not the best homography."
  - 구현: [Hartley 정규화](src/homography.py#L79) · [RANSAC 후 전체 인라이어 refit](src/homography.py#L302)
  - 결과·근거: [E3 결과 (cond(AᵀA) 19 vs 3.3×10¹³)](report/report.md#L97)

## 2.3 Comparison Experiments (PDF 2쪽)

### 2.3-a. 실험마다 실행 전 예측, 본인 데이터의 그림 ≥ 1·표 ≥ 1, 차이 해석
- [ ] **✅** · PDF 2쪽, §2.3 첫 문단
  > "For each experiment, write a prediction before running it, report the result with at least one figure and one table from your own data, and interpret the difference between the two."
  - 결과·근거: [예측 기록 (11/24, 실험 전)](logs/predictions.md) · [보고서 §3 (실험마다 예측·일치 여부·표·그림·해석)](report/report.md#L36) · [AI 초안을 검토·채택했다는 기록](logs/ai_usage.md#L31)
  - 메모: 예측은 AI 초안을 본인이 하나씩 검토하고 생각과 일치해 채택. AI 사용 기록에 명시

### 2.3-E1a. Detector: Harris(고정 스케일) vs SIFT, 같은 descriptor, 인접 프레임 + 1.5/2/3× 축소
- [ ] **⚠️** · PDF 2쪽, §2.3 E1a
  > "your Harris (at a fixed scale) vs. your SIFT detector, both with your descriptor — correct matches between adjacent frames, and between one frame and its copies downscaled by 1.5×, 2×, and 3×. The true correspondence of these pairs is known exactly; test_pairs.py builds them and scores your matches."
  - 구현: [src/experiments/e1a.py](src/experiments/e1a.py) · [`--e1a` 플래그](main.py#L241)
  - 결과·근거: [table_copies.md](results/E1a/table_copies.md) · [table_adjacent.md](results/E1a/table_adjacent.md) · [fig_copies_correct.png](results/E1a/fig_copies_correct.png) · [fig_adjacent.png](results/E1a/fig_adjacent.png) · [notes.md](results/E1a/notes.md) · [설정·seed](results/E1a/config_used.json) · [보고서 E1a](report/report.md#L40)
  - 확인 방법: `python main.py --e1a`
  - 메모: 축소 복사본은 `test_pairs.correct_matches`로 정확 채점. 인접 프레임은 정답이 없어 손으로 찍은 5점 기준 H로 근사 판정(5/10 px) — 이 판정 방식이 본인 판단 항목

### 2.3-E1b. Improving SIFT: 강의 그대로에서 시작, 개선 하나씩(출처·동기·전후), 하나씩 제거, 효과 없던 것도
- [ ] **⚠️** · PDF 2쪽, §2.3 E1b
  > "start from the descriptor exactly as in the lecture. On the downscaled pairs and on copies of one frame rotated by 15°, 30°, and 90°, find what limits it and add improvements one at a time — from the original paper or elsewhere, cited. For each, state the failure that motivated it and report correct matches and precision before and after. Then remove each improvement from your final version and report the change. Report improvements that did not help as well."
  - 구현: [src/experiments/e1b.py](src/experiments/e1b.py) · [`--e1b` 플래그](main.py#L241)
  - 결과·근거: [table_steps.md](results/E1b/table_steps.md) · [table_ablation.md](results/E1b/table_ablation.md) · [table_diagnostics.md](results/E1b/table_diagnostics.md) · [fig_baseline_vs_final.png](results/E1b/fig_baseline_vs_final.png) · [fig_orientation_error.png](results/E1b/fig_orientation_error.png) · [notes.md](results/E1b/notes.md) · [설정·seed](results/E1b/config_used.json) · [보고서 E1b](report/report.md#L54)
  - 확인 방법: `python main.py --e1b`
  - 메모: 개선 후보·출처: [sift_variants.py](src/sift_variants.py#L18), 동기·유지 결정: [experiments/e1b.json](experiments/e1b.json#L16). 인용 절 번호는 Lowe(2004) 원문과 대조함. 동기 문구는 AI 작성 — 본인 확인

### 2.3-E2. Ratio test: off/0.6/0.75/0.9 — 매칭 수, inlier ratio, 필요한 RANSAC 반복 수
- [ ] **✅** · PDF 2쪽, §2.3 E2
  > "off / 0.6 / 0.75 / 0.9 — number of matches, inlier ratio, RANSAC iterations needed"
  - 구현: [src/experiments/e2.py](src/experiments/e2.py) · [`--e2` 플래그](main.py#L241)
  - 결과·근거: [table_ratio.md](results/E2/table_ratio.md) · [fig_matches_inliers.png](results/E2/fig_matches_inliers.png) · [fig_iterations.png](results/E2/fig_iterations.png) · [notes.md](results/E2/notes.md) · [설정·seed](results/E2/config_used.json) · [보고서 E2](report/report.md#L82)
  - 확인 방법: `python main.py --e2`
  - 메모: 이론값 N = ⌈log(1−p)/log(1−w⁴)⌉: [required_iterations](src/homography.py#L207)

### 2.3-E3. Homography: 4점 모델 vs 전체 인라이어 refit × 정규화, 손으로 찍은 5점 재투영 오차
- [ ] **✅** · PDF 2쪽, §2.3 E3
  > "the 4-point RANSAC model vs. refitting on all inliers, with and without coordinate normalization — reprojection error on five check points you mark by hand for each pair"
  - 구현: [src/experiments/e3.py](src/experiments/e3.py) · [`--e3` 플래그](main.py#L241)
  - 결과·근거: [table_conditions.md](results/E3/table_conditions.md) · [table_per_pair.md](results/E3/table_per_pair.md) · [table_points.md](results/E3/table_points.md) · [fig_error_per_pair.png](results/E3/fig_error_per_pair.png) · [fig_error_summary.png](results/E3/fig_error_summary.png) · [notes.md](results/E3/notes.md) · [설정·seed](results/E3/config_used.json) · [보고서 E3](report/report.md#L97)
  - 확인 방법: `python main.py --e3`

### 2.3-E4. RANSAC: 20/100/500회 × τ = 1/3/10 px — 인라이어와 10회 분산
- [ ] **✅** · PDF 2쪽, §2.3 E4
  > "20 / 100 / 500 iterations and τ = 1 / 3 / 10 px — inliers, and variance over 10 runs"
  - 구현: [src/experiments/e4.py](src/experiments/e4.py) · [`--e4` 플래그](main.py#L241)
  - 결과·근거: [table_conditions.md](results/E4/table_conditions.md) · [table_degenerate_check.md](results/E4/table_degenerate_check.md) · [fig_inliers_mean.png](results/E4/fig_inliers_mean.png) · [fig_inliers_std.png](results/E4/fig_inliers_std.png) · [fig_std_vs_iterations.png](results/E4/fig_std_vs_iterations.png) · [notes.md](results/E4/notes.md) · [설정·seed](results/E4/config_used.json) · [보고서 E4](report/report.md#L113)
  - 확인 방법: `python main.py --e4`
  - 메모: 같은 seed 10개를 모든 조건에 사용, 분산은 `inliers_variance` 열

### 2.3-E5. Warping: forward vs inverse, nearest vs bilinear — hole 수
- [ ] **✅** · PDF 2쪽, §2.3 E5
  > "forward vs. inverse, nearest vs. bilinear — number of holes"
  - 구현: [src/experiments/e5.py](src/experiments/e5.py) · [`--e5` 플래그](main.py#L241)
  - 결과·근거: [table_holes.md](results/E5/table_holes.md) · [table_holes_per_frame.md](results/E5/table_holes_per_frame.md) · [fig_holes.png](results/E5/fig_holes.png) · [fig_zoom_holes.png](results/E5/fig_zoom_holes.png) · [notes.md](results/E5/notes.md) · [설정·seed](results/E5/config_used.json) · [보고서 E5](report/report.md#L127)
  - 확인 방법: `python main.py --e5`
  - 메모: hole 정의: [count_holes](src/warping.py#L266)

### 2.3-E6. Blending: α·I₁ + (1−α)·I₂, band 0/10/50/200 px/whole — seam visibility, ghosting
- [ ] **✅** · PDF 2쪽, §2.3 E6
  > "blend the overlap as α·I₁ + (1 − α)·I₂, with α falling linearly from 1 to 0 across a band centered at the middle of the overlap. Compare band widths of 0 (a hard seam: each pixel from one frame only), 10, 50, and 200 px, and the whole overlap as in class — seam visibility and ghosting"
  - 구현: [src/experiments/e6.py](src/experiments/e6.py) · [`--e6` 플래그](main.py#L241)
  - 결과·근거: [table_bands.md](results/E6/table_bands.md) · [table_per_pair.md](results/E6/table_per_pair.md) · [fig_seam.png](results/E6/fig_seam.png) · [fig_ghost.png](results/E6/fig_ghost.png) · [fig_zoom_crops.png](results/E6/fig_zoom_crops.png) · [notes.md](results/E6/notes.md) · [설정·seed](results/E6/config_used.json) · [보고서 E6](report/report.md#L140)
  - 확인 방법: `python main.py --e6`
  - 메모: 지표 정의: [blend_metrics](src/blending.py#L148) (대리 지표, 확대 그림과 함께 판단)

### 2.3-E7. Frame interval: every 5/15/30/60 — 쌍당 인라이어, 마지막 프레임 누적 오차
- [ ] **⚠️** · PDF 2쪽, §2.3 E7
  > "every 5 / 15 / 30 / 60 frames — inliers per pair, accumulated error at the last frame"
  - 구현: [src/experiments/e7.py](src/experiments/e7.py) · [`--e7` 플래그](main.py#L241)
  - 결과·근거: [table_intervals.md](results/E7/table_intervals.md) · [table_pairs.md](results/E7/table_pairs.md) · [table_reference_chain.md](results/E7/table_reference_chain.md) · [fig_inliers_per_pair.png](results/E7/fig_inliers_per_pair.png) · [fig_inliers_mean.png](results/E7/fig_inliers_mean.png) · [fig_accumulated_error.png](results/E7/fig_accumulated_error.png) · [notes.md](results/E7/notes.md) · [설정·seed](results/E7/config_used.json) · [보고서 E7](report/report.md#L152)
  - 확인 방법: `python main.py --e7`
  - 메모: 누적 오차의 정의(손으로 찍은 anchor 기준)는 직접 설계: [ASSUMPTIONS E7 정의](ASSUMPTIONS.md#L157). 간격별 차이가 기준 불확실도 안이라 결론을 못 냄 — 해석 확인

### 2.3-E8. Reference frame: first vs middle — 끝 프레임 면적 늘어남, canvas 크기
- [ ] **✅** · PDF 2쪽, §2.3 E8
  > "first vs. middle — area stretch of the end frames, canvas size"
  - 구현: [src/experiments/e8.py](src/experiments/e8.py) · [`--e8` 플래그](main.py#L241)
  - 결과·근거: [table_reference.md](results/E8/table_reference.md) · [table_stretch_per_frame.md](results/E8/table_stretch_per_frame.md) · [fig_stretch.png](results/E8/fig_stretch.png) · [fig_panoramas.png](results/E8/fig_panoramas.png) · [notes.md](results/E8/notes.md) · [설정·seed](results/E8/config_used.json) · [보고서 E8](report/report.md#L167)
  - 확인 방법: `python main.py --e8`
  - 메모: 면적 늘어남 정의: [area_stretch](src/warping.py#L76)

### 2.3-E9. Parallax: Set 2에 같은 파이프라인 — 어디서·어떻게 깨지는지
- [ ] **✅** · PDF 2쪽, §2.3 E9
  > "run the same pipeline on Set 2 — where and how it breaks"
  - 구현: [src/experiments/e9.py](src/experiments/e9.py) · [`--e9` 플래그](main.py#L241)
  - 결과·근거: [table_pairs.md](results/E9/table_pairs.md) · [fig_pair_00_layers.png](results/E9/fig_pair_00_layers.png) · [fig_pair_01_layers.png](results/E9/fig_pair_01_layers.png) · [fig_overlap_difference.png](results/E9/fig_overlap_difference.png) · [panorama_attempt.jpg](results/E9/panorama_attempt.jpg) · [notes.md](results/E9/notes.md) · [설정·seed](results/E9/config_used.json) · [보고서 E9](report/report.md#L179)
  - 확인 방법: `python main.py --e9`

### 2.3-CP. Check points: 인접 쌍마다 손으로 5점, 겹침에 고르게, 추출 프레임 좌표, 지정 JSON
- [ ] **✅** · PDF 2쪽, §2.3 Check points
  > "For each pair of adjacent frames, pick five points by hand that show the same physical spot in both frames … spread across the region where the two frames overlap. … Use the extracted frames, not the original video, and choose the points yourself instead of taking them from your matches … The reprojection error of a homography H is the average distance in pixels between H applied to each point in the first frame and the point you marked in the second. Save the points as JSON, keyed by frame pair: {"0-1": [[x, y, x', y'], ...], ...}"
  - 구현: [점 찍기 도구 (매칭 결과를 쓰지 않음)](tools/annotate_checkpoints.py#L58) · [재투영 오차 정의](src/checkpoints.py#L114) · [형식·위치 검증](src/checkpoints.py#L46)
  - 결과·근거: [set1_default.json (3쌍 × 5점)](data/checkpoints/set1_default.json) · [확인용 overlay 그림](data/checkpoints/set1_default_check) · [set1_every60.json (E7 anchor, 6쌍 × 10점)](data/checkpoints/set1_every60.json)
  - 확인 방법: `python main.py --validate-checkpoints --frames set1_default`

## 2.4 Result Analysis and Discussion (PDF 3쪽)

### 2.4-0. 결과를 표·그림으로 요약
- [ ] **✅** · PDF 3쪽, §2.4 첫 문장
  > "Summarize your experimental results in tables and figures, and discuss the following:"
  - 결과·근거: [보고서 §3](report/report.md#L36) · [보고서 §4](report/report.md#L192)

### 2.4-Q1. 단계별로 가장 잘 된 선택과 이유
- [ ] **⚠️** · PDF 3쪽, §2.4 1번째 질문
  > "Which choice at each step worked best on your data, and why do you think it did?"
  - 결과·근거: [보고서 §4 Q1](report/report.md#L194)
  - 메모: AI 초안. 본인이 설명할 수 있어야 함 (§4: 설명하지 못하면 감점)

### 2.4-Q2. 강의 예측과 다른 결과와 원인
- [ ] **⚠️** · PDF 3쪽, §2.4 2번째 질문
  > "Where did your results disagree with what the lectures would predict, and what explains the gap?"
  - 결과·근거: [보고서 §4 Q2](report/report.md#L195)
  - 메모: AI 초안. 본인이 설명할 수 있어야 함 (§4: 설명하지 못하면 감점)

### 2.4-Q3. 강의 밖에서 필요했던 것: 증상·추가한 것·출처·제거 시 변화
- [ ] **⚠️** · PDF 3쪽, §2.4 3번째 질문
  > "What else did you need that was not covered in class, beyond the SIFT improvements in E1b? For each such part of your code, state the symptom you observed, what you added, where you learned it, and what happens when you remove it."
  - 결과·근거: [보고서 §4 Q3](report/report.md#L196) · [강의 범위 밖 요소 표](ASSUMPTIONS.md#L23) · [퇴화 검사 on/off 측정](results/E4/table_degenerate_check.md)
  - 메모: AI 초안. 본인이 설명할 수 있어야 함 (§4: 설명하지 못하면 감점)

### 2.4-Q4. Set 2가 실패하는 이유와 위반한 가정
- [ ] **⚠️** · PDF 3쪽, §2.4 4번째 질문
  > "Why does Set 2 fail, and which assumption of the homography model does it violate?"
  - 결과·근거: [보고서 §4 Q4](report/report.md#L201)
  - 메모: AI 초안. 본인이 설명할 수 있어야 함 (§4: 설명하지 못하면 감점)

### 2.4-Q5. 평면 파노라마 평가, 휴대폰과의 차이, 다음 시도
- [ ] **⚠️** · PDF 3쪽, §2.4 5번째 질문
  > "Is a planar panorama satisfactory? What does your phone do differently, and what would you try next?"
  - 결과·근거: [보고서 §4 Q5](report/report.md#L202)
  - 메모: AI 초안. 본인이 설명할 수 있어야 함 (§4: 설명하지 못하면 감점)

## 3. Deliverables (PDF 3쪽)

### 3-a. 최종 보고서 PDF, 10쪽 이하
- [ ] **⚠️** · PDF 3쪽, §3 Final report
  > "Final report (PDF, up to 10 pages): capture settings, pipeline overview, experiments, result analysis, a dated log of what failed and what you changed, and a record of your AI use"
  - 구현: [보고서 원본 report.md](report/report.md) · [PDF 변환 tools/build_report.py](tools/build_report.py)
  - 결과·근거: [report.pdf (8쪽)](report/report.pdf) · [촬영 설정](report/report.md#L10) · [파이프라인 개요](report/report.md#L20) · [실험](report/report.md#L36) · [결과 분석](report/report.md#L192) · [날짜별 실패·수정](report/report.md#L204) · [AI 사용 기록](report/report.md#L216) · [참고문헌](report/report.md#L222)
  - 확인 방법: `python tools/build_report.py` → 쪽수 출력
  - 메모: 이름·학번이 `[[ ]]`로 비어 있음: [보고서 첫 줄](report/report.md#L3)

### 3-b. 날짜별 실패·수정 기록
- [ ] **✅** · PDF 3쪽, §3 Final report
  > "a dated log of what failed and what you changed"
  - 결과·근거: [logs/development_log.md (전체)](logs/development_log.md) · [촬영 후 기록](logs/development_log.md#L27) · [보고서 §5 요약](report/report.md#L204)

### 3-c. 소스 코드: GitHub 링크, 단계별 함수, 실험마다 플래그 하나, README, requirements.txt
- [ ] **✅** · PDF 3쪽, §3 Source code
  > "Source code (GitHub repository link): one function per step, each experiment reproducible with a single command-line flag; include README and requirements.txt"
  - 구현: [단계별 함수 표 (README 7절)](README.md#L137) · [실험 플래그](main.py#L241) · [README.md](README.md) · [requirements.txt](requirements.txt)
  - 메모: 저장소: https://github.com/mingyu-gif/cv-term-project-panorama (2026-12-10 첫 업로드). 보고서 첫 줄에 링크 있음

### 3-d. 데이터: 원본 영상, 추출 프레임 + summary.json, 모든 실험 통계, check point JSON, 최종 파노라마
- [ ] **✅** · PDF 3쪽, §3 Data
  > "original videos (as a cloud-storage link if a file exceeds GitHub's limit), the extracted frames with the summary.json from extract_frames.py, the statistics of every experiment, the check points (JSON), and the final panoramas"
  - 결과·근거: [원본 영상 (68 MB, 58 MB < 100 MB)](data/videos) · [추출 프레임 + summary.json](data/frames) · [실험 통계 results/](results) · [check point JSON](data/checkpoints) · [최종 파노라마](results/baseline/panorama.png)
  - 메모: GitHub는 50 MB 넘는 파일에 경고만 표시. 특징 캐시(results/_cache)와 합성 workspace는 .gitignore로 제외

## 4. Important Notes (PDF 3쪽)

### 4-a. 내장 파노라마 사용 금지, 렌즈·줌 바뀐 영상은 재촬영
- [ ] **✅** · PDF 3쪽, §4 첫째
  > "Using the built-in panorama as input receives no credit. Footage in which the lens or zoom changed must be re-shot."
  - 결과·근거: [촬영 기록 (1×, 변경 없음)](logs/capture_record.md#L10) · [프레임 육안 확인 메모](logs/capture_record.md#L30)

### 4-b. 생성형 AI 사용 기록: 물은 것, 유지·변경과 이유, 본인이 찾은 AI 오류 ≥ 1
- [ ] **⚠️** · PDF 3쪽, §4 둘째
  > "Use of generative AI tools (ChatGPT, Claude, etc.) is permitted, but it must be documented in the report: what you asked, what you kept or changed and why, and at least one error you found in the AI's output."
  - 결과·근거: [보고서 §6](report/report.md#L216) · [logs/ai_usage.md](logs/ai_usage.md) · [본인이 찾은 AI 오류 표](logs/ai_usage.md#L36) · [AI에게 준 작업 지시서](CLAUDE_CV_PROJECT_IMPLEMENTATION_BRIEF.md)
  - 메모: 오류 2건은 본인이 실제로 발견한 것(점 이동량 안내 오류, 주석 도구 단축키 충돌). 표현과 범위를 본인이 확인

### 4-c. 기종과 촬영 설정(해상도, 흔들림 보정) 기록
- [ ] **✅** · PDF 3쪽, §4 셋째
  > "Record your phone model and its capture settings (resolution, and whether video stabilization was on) in the final report."
  - 결과·근거: [보고서 §1](report/report.md#L10) · [흔들림 보정 메모](logs/capture_record.md#L28)

### 4-d. 보고서의 모든 숫자를 코드·통계 파일로 재현
- [ ] **✅** · PDF 3쪽, §4 넷째
  > "Every number in the report must be reproducible from the submitted code and statistics files."
  - 구현: [`--all-experiments`](main.py#L303)
  - 결과·근거: [results/ (실험별 table_*.csv, raw_*)](results) · [실행 요약](results/all_experiments_summary.json)
  - 메모: E1a 기준 H 어긋남, E3 인라이어 잔차·점별 오차, E4 퇴화 검사도 결과 파일에 저장됨

### 4-e. 강의 밖 기법은 설명할 수 있어야 함
- [ ] **⚠️** · PDF 3쪽, §4 다섯째
  > "Using techniques beyond the lectures is not penalized; using them without being able to explain them will be penalized."
  - 결과·근거: [강의노트 대조표](ASSUMPTIONS.md#L7) · [강의 범위 밖 요소](ASSUMPTIONS.md#L23) · [E1b 개선별 설명·출처](src/sift_variants.py#L18)
  - 메모: 본인 몫: 각 기법을 직접 설명할 수 있는지 확인

### 4-f. Set 2 실패는 숨기지 말고 분석
- [ ] **✅** · PDF 3쪽, §4 여섯째
  > "Set 2 failing to stitch is expected. Analyze how it fails rather than trying to hide it."
  - 결과·근거: [보고서 E9](report/report.md#L179) · [results/E9](results/E9)

### 4-g. 남의 코드 참고 시 출처, 그대로 복사는 표절
- [ ] **✅** · PDF 3쪽, §4 일곱째
  > "If you reference others' code, you must cite the source; verbatim copying will be treated as plagiarism."
  - 결과·근거: [보고서 참고문헌](report/report.md#L222)
  - 메모: 외부 코드를 복사하지 않음(OpenCV 교차 검증은 테스트 전용). 참고한 문헌·문서는 참고문헌에 표기

## 5. 본인이 판단·확인해야 할 것 (⚠️ 항목 모음)

| # | 항목 | 지금 정해 둔 것 | 바꾸려면 |
|---|---|---|---|
| 1 | E1a 인접 프레임 판정 | 손으로 찍은 5점 기준 H에서 5·10 px | 보고서 E1a 문단 |
| 2 | E1b 유지 개선 | scale_window, orient_interp, trilinear, clip, upsample, multi_orient | `experiments/e1b.json`의 keep → `--e1b` → `--freeze-descriptor` → `--all-experiments` |
| 3 | E1b 동기 문구 | 측정값 기반, 일부 '가설' 표시 | `experiments/e1b.json`, 보고서 E1b 표 |
| 4 | 최종 설정 | ratio 0.75, RANSAC 1000회·τ 3, 기준 frame 1, inverse+bilinear, band 50 px | `config/pipeline.json` → `--all-experiments` |
| 5 | 해석·분석 5문항 | AI 초안 | 보고서 §3·§4 |
| 6 | AI 사용 기록과 본인이 찾은 오류 | 실제로 있었던 2건 | 보고서 §6, `logs/ai_usage.md` |
| 7 | 저장소 포함 범위 | 강의노트·과제 PDF·캐시·합성 workspace 제외, 합성 데모 결과 포함 | `.gitignore` |
| 8 | 선택: E9 근거리/원거리 점 | 안 함 | `python main.py --annotate --frames set2_default --mode nearfar` |

## 6. 아직 남은 것 (⬜)

- [ ] 보고서의 `[[이름]]`, `[[학번]]` 채우기 → `python tools/build_report.py`
- [ ] 제출할 보고서 정하기: 저장소의 `report/report.md`는 지금 공유용 내용이고, 이전 제출용 원본은 `report/report_full.md`(컴퓨터에만 있음)

