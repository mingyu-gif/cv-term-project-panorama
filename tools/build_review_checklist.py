#!/usr/bin/env python3
"""Build REVIEW_CHECKLIST.md: every requirement of the assignment PDF, in order, with links to the code
lines, result files and report sections that satisfy it.

    python tools/build_review_checklist.py

Line numbers are looked up in the actual files every time, so re-run this after editing code or the
report. A pattern that is not found stops the script (no broken link is written).
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PDF = "<Computer Vision - Term Project(1).pdf>"
RP = "report/report.md"


def L(label, path, pattern):
    p = ROOT / path
    if not p.exists():
        raise SystemExit(f"missing file: {path}")
    for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if pattern in line:
            return f"[{label}]({path.replace(' ', '%20')}#L{i})"
    raise SystemExit(f"pattern not found in {path}: {pattern!r}")


def F(label, path):
    if not (ROOT / path).exists():
        raise SystemExit(f"missing: {path}")
    return f"[{label}]({path.replace(' ', '%20')})"


out = []
w = out.append


def item(rid, title, page, section, quote, status, impl=(), evidence=(), check=None, note=None):
    w(f"### {rid}. {title}")
    w(f"- [ ] **{status}** · PDF {page}쪽, {section}")
    w(f"  > {quote}")
    if impl:
        w("  - 구현: " + " · ".join(impl))
    if evidence:
        w("  - 결과·근거: " + " · ".join(evidence))
    if check:
        w(f"  - 확인 방법: {check}")
    if note:
        w(f"  - 메모: {note}")
    w("")


def build():
    pages = "?"
    try:
        import subprocess
        info = subprocess.run(["pdfinfo", str(ROOT / "report" / "report.pdf")], capture_output=True, text=True).stdout
        pages = next(l.split()[-1] for l in info.splitlines() if l.startswith("Pages:"))
    except Exception:
        pass

    w("# 검토 체크리스트 — 과제 요구사항 ↔ 작업물")
    w("")
    w("과제 PDF의 요구사항을 **나온 순서대로** 모두 적고, 각 항목마다 PDF 위치(쪽·절)와 원문, 작업물 링크, 확인 방법을")
    w("붙였다. 링크는 VSCode에서 클릭하면 해당 파일의 해당 줄로 이동한다(줄 번호는 `python tools/build_review_checklist.py`가")
    w(f"실제 파일에서 찾아 넣음). 과제 PDF: [{PDF[1:-1]}]({PDF}) — 3쪽.")
    w("")
    w("**상태 표시**: ✅ 충족 · ⚠️ 충족했지만 본인 확인·판단이 필요 · ⬜ 아직 안 됨. 확인을 마친 항목은 `[ ]`를 `[x]`로 바꾸면 된다.")
    w("")
    w("**한 번에 전체 확인하는 명령**")
    w("```bash")
    w("python main.py --self-test        # 제공 파일 무결성 + test_pairs self-check + 금지 API 검사 + 단위·통합 테스트")
    w("python main.py --status           # 영상·프레임·check point·예측·실험 결과 준비 상태")
    w("python main.py --all-experiments  # E1a–E9 + 최종 파노라마 재실행 (약 3분, 결과는 results/)")
    w("python tools/build_report.py      # report/report.md → report/report.pdf (쪽수 출력)")
    w("```")
    w("")
    w("최근 확인 결과: " + F("results/self_test/report.md", "results/self_test/report.md"))
    w("")

    w("## 1. Overview (PDF 1쪽)")
    w("")
    item("1", "직접 찍은 영상으로 파노라마, 단계별 선택을 비교·설명", 1, "§1 Overview",
         '"build a panorama from a video you shoot with your own smartphone … compare the choices available at each step on your own data and to explain, with the concepts from the lectures, why one choice works better than another."',
         "✅",
         impl=[L("파이프라인 `stitch`", "src/pipeline.py", "def stitch("), L("실행 진입점 `main.py`", "main.py", "def main(")],
         evidence=[F("최종 파노라마", "results/baseline/panorama.png"), L("보고서 §3 실험", RP, "## 3. 실험"), L("보고서 §4 분석", RP, "## 4. 분석")])

    w("## 2.1 Capturing the Video (PDF 1쪽)")
    w("")
    item("2.1-a", "촬영 조건: 메인 1×, 가로, 4K/1080p, 30 fps, 노출·초점 고정", 1, "§2.1 첫 문단",
         '"Use the main (1×) lens in landscape orientation at 4K (or 1080p) & 30 fps, with exposure and focus locked."',
         "✅",
         evidence=[L("촬영 기록", "logs/capture_record.md", "| 스마트폰 기종"), L("보고서 §1", RP, "## 1. 촬영"),
                   F("Set 1 summary.json", "data/frames/set1_default/summary.json"), F("capture_check.json", "data/frames/set1_default/capture_check.json")],
         check="`python main.py --check-capture` (해상도·fps·방향은 파일에서 자동 확인, 렌즈·노출 고정은 촬영자 기록)")
    item("2.1-b", "Set 1: 제자리, 한 방향, 10°/s 미만, 총 60–80°", 1, "§2.1 Set 1",
         '"Standing in one place, rotate the camera slowly (under 10° per second) in one direction over a total sweep of 60–80°."',
         "✅",
         impl=[L("60–80° 재검사 (extract_frames.py는 40–90°만 경고)", "src/capture.py", "def check_summary(")],
         evidence=[F("영상 IMG_3659.MOV", "data/videos/set1/IMG_3659.MOV"), L("추정 78°, 속도", "logs/capture_record.md", "summary.json 추정 sweep")],
         note="각도·속도는 화각 70° 가정의 추정치. 78°는 범위 안이지만 상한에 가까움")
    item("2.1-c", "Set 2: 같은 장면, 옆으로 2–3 m, 1 m 이내 물체", 1, "§2.1 Set 2",
         '"Record the same scene while walking 2–3 m sideways, with an object within 1 m in view. This set is meant to break the pipeline."',
         "✅",
         evidence=[F("영상 IMG_3660.MOV", "data/videos/set2/IMG_3660.MOV"), F("추출 프레임 3장", "data/frames/set2_default"), L("걸은 거리 기록", "logs/capture_record.md", "걸은 거리")],
         note="걸은 거리(약 2–3 m)는 촬영자 추정")
    item("2.1-d", "`extract_frames.py`로 추출, 경고 시 재촬영", 1, "§2.1 마지막 문단",
         '"Extract frames with the provided script extract_frames.py. It reports your panning speed, sweep angle, and blur, and warns you when the footage falls outside the protocol. Re-shoot when it does."',
         "✅",
         impl=[L("제공 스크립트를 그대로 호출 (수정 안 함)", "src/prepare.py", "def run_extract("), L("프레임 세트별 옵션", "src/config.py", "FRAME_SETS = {")],
         evidence=[F("추출 결과 data/frames/", "data/frames"), F("prepare_report.json", "data/frames/prepare_report.json"), L("경고 없음 → 재촬영 안 함", "logs/capture_record.md", "재촬영 여부")],
         check="`md5sum extract_frames.py test_pairs.py` = " + L("기록된 원본 md5", "tools/provided_files.json", '"extract_frames.py"'))

    w("## 2.2 Building the Pipeline (PDF 1–2쪽)")
    w("")
    item("2.2-a", "NumPy 구현, 인접 쌍마다 H, 모든 프레임을 한 좌표계로", 1, "§2.2 첫 문단",
         '"Implement the following steps in NumPy. Estimate a homography for each adjacent pair of frames, then bring all frames into a single coordinate system."',
         "✅",
         impl=[L("인접 쌍 H `pairwise_homographies`", "src/pipeline.py", "def pairwise_homographies("), L("한 좌표계로 `stitch`", "src/pipeline.py", "def stitch(")],
         evidence=[F("pairwise_H.json", "results/baseline/pairwise_H.json"), F("chained_H.json", "results/baseline/chained_H.json")])
    item("2.2-b", "Detection: 직접 구현한 Harris와 SIFT 검출기", 1, "§2.2 Detection",
         '"Harris and the SIFT key-point detector, both your own implementation. For SIFT, build a Gaussian scale space over at least two octaves, take differences of Gaussians, and keep the 26-neighbor extrema above a contrast threshold."',
         "✅",
         impl=[L("`harris_response` (Sobel, 2차 모멘트, R)", "src/detection.py", "def harris_response("), L("`harris_detect` (임계값, NMS)", "src/detection.py", "def harris_detect("),
               L("`build_scale_space` (≥ 2 옥타브 강제, DoG)", "src/detection.py", "def build_scale_space("), L("2 옥타브 강제 줄", "src/detection.py", "n_octaves = max(2"),
               L("`find_dog_extrema` (26 이웃, 대비 임계값)", "src/detection.py", "def find_dog_extrema("), L("`sift_detect`", "src/detection.py", "def sift_detect(")],
         evidence=[L("강의노트 대조표", "ASSUMPTIONS.md", "## 강의노트 대조표"), L("26-이웃 brute-force 대조 테스트", "tests/test_detection.py", "def test_extrema_match_brute_force")],
         check="`python -m unittest tests.test_detection`")
    item("2.2-c", "Description: 36-bin 주방향, 회전한 16×16 창, 4×4×8, 단위 길이 정규화", 1, "§2.2 Description",
         '"a dominant orientation from a 36-bin gradient histogram, a 16×16 window turned to that orientation, 4×4 cells of 8-bin histograms, normalized to unit length"',
         "✅",
         impl=[L("36-bin, 16×16 창 (강의 기본형)", "src/description.py", "def _orientation_histograms_window("), L("주방향 = peak bin", "src/description.py", "def assign_orientations("),
               L("회전한 16×16 창, 4×4×8", "src/description.py", "def _descriptor_group("), L("단위 길이 정규화", "src/description.py", "def normalize_descriptors("), L("`sift_describe`", "src/description.py", "def sift_describe(")],
         evidence=[L("강의노트 6강 s86–91 대조", "ASSUMPTIONS.md", "| 주방향 |"), L("128차원·단위 길이 테스트", "tests/test_description.py", "def test_shape_and_unit_norm"), L("90° 회전 불변 테스트", "tests/test_description.py", "def test_rotation_invariance_90deg")])
    item("2.2-d", "Matching: 최근접 이웃 + ratio test", 1, "§2.2 Matching",
         '"nearest neighbor with the ratio test"', "✅",
         impl=[L("`match_descriptors`", "src/matching.py", "def match_descriptors(")],
         evidence=[L("ratio test 예시 테스트", "tests/test_matching.py", "def test_ratio_test_known_example")])
    item("2.2-e", "Homography: RANSAC 안의 DLT (Ah = 0)", 1, "§2.2 Homography",
         '"the direct linear transform (Aℎ = 0) inside RANSAC"', "✅",
         impl=[L("A 행렬", "src/homography.py", "def dlt_matrix("), L("AᵀA 최소 고유벡터 (강의 7강 s41)", "src/homography.py", "def solve_Ah0("), L("`dlt`", "src/homography.py", "def dlt(src"),
               L("`ransac_homography`", "src/homography.py", "def ransac_homography(")],
         evidence=[L("정답 H 복원 테스트", "tests/test_homography.py", "def test_exact_recovery"), L("30 % 아웃라이어 RANSAC 테스트", "tests/test_homography.py", "def test_recovers_inliers")])
    item("2.2-f", "Chaining: 기준 프레임 선택, 인접 H 곱으로 모든 프레임 매핑", 1, "§2.2 Chaining",
         '"choose a reference frame and multiply the pairwise homographies so that every frame maps into it"', "✅",
         impl=[L("`resolve_reference`", "src/chaining.py", "def resolve_reference("), L("`chain_to_reference`", "src/chaining.py", "def chain_to_reference(")],
         evidence=[L("방향 테스트 (first/middle)", "tests/test_chaining_warping.py", "def test_direction_first_and_middle"), F("chained_H.json", "results/baseline/chained_H.json")])
    item("2.2-g", "Warping: inverse + bilinear, 비교용 forward", 1, "§2.2 Warping",
         '"inverse warping with bilinear interpolation; also implement forward warping for comparison"', "✅",
         impl=[L("`inverse_warp`", "src/warping.py", "def inverse_warp("), L("bilinear 보간", "src/imgproc.py", "def bilinear_sample("), L("`forward_warp` (nearest·bilinear splatting)", "src/warping.py", "def forward_warp(")],
         evidence=[L("확대 시 forward만 hole 테스트", "tests/test_chaining_warping.py", "def test_forward_magnification_has_holes_inverse_none")])
    item("2.2-h", "Blending: 겹침 영역의 α map", 1, "§2.2 Blending",
         '"an α map over the overlapping region"', "✅",
         impl=[L("`band_alpha` (α map)", "src/blending.py", "def band_alpha("), L("`blend_pair`", "src/blending.py", "def blend_pair("), L("순차 합성 `composite`", "src/blending.py", "def composite(")],
         evidence=[L("band 0/10/50/200/whole 테스트", "tests/test_blending.py", "def test_band_widths")])
    item("2.2-i", "라이브러리 제한 (I/O, 색 변환, 그리기, numpy.linalg만)", 2, "§2.2 Libraries",
         '"Libraries may be used only for image and video I/O, color conversion, drawing, and linear algebra (numpy.linalg). Functions that replace an entire step (e.g., cv2.findHomography, cv2.warpPerspective, cv2.BFMatcher, cv2.Stitcher) are not allowed, except to cross-check your own result."',
         "✅",
         impl=[L("허용 목록 검사 도구", "tools/check_forbidden_api.py", "ALLOWED_EXACT = {")],
         evidence=[L("교차 검증 전용 폴더 (파이프라인에서 분리)", "tests/crosscheck/test_opencv_crosscheck.py", '"""CROSS-CHECK ONLY')],
         check="`python tools/check_forbidden_api.py` → 위반 0건")
    item("2.2-j", "기준 프레임 선택 (2장 초과는 강의 밖)", 2, "§2.2 두 번째 문단",
         '"The lectures covered only the two-image case. Which frame to use as the reference is left for you to decide."',
         "✅",
         impl=[L("설정 `reference`", "config/pipeline.json", '"reference"')],
         evidence=[L("E8 first vs middle", RP, "### E8"), L("결정 근거 (보고서 §2 최종 설정)", RP, "**최종 설정")])
    item("2.2-k", "힌트: A의 열 스케일(정규화), best sample ≠ best homography(refit)", 2, "§2.2 Two hints",
         '"when solving A h = 0, consider what pixel coordinates in the hundreds do to the scale of the columns of A; and remember that the four matches chosen by RANSAC are the best sample, not the best homography."',
         "✅",
         impl=[L("Hartley 정규화", "src/homography.py", "def normalization_transform("), L("RANSAC 후 전체 인라이어 refit", "src/homography.py", "if refit:")],
         evidence=[L("E3 결과 (cond(AᵀA) 19 vs 3.3×10¹³)", RP, "### E3")])

    w("## 2.3 Comparison Experiments (PDF 2쪽)")
    w("")
    item("2.3-a", "실험마다 실행 전 예측, 본인 데이터의 그림 ≥ 1·표 ≥ 1, 차이 해석", 2, "§2.3 첫 문단",
         '"For each experiment, write a prediction before running it, report the result with at least one figure and one table from your own data, and interpret the difference between the two."',
         "✅",
         evidence=[F("예측 기록 (11/24, 실험 전)", "logs/predictions.md"), L("보고서 §3 (실험마다 예측·일치 여부·표·그림·해석)", RP, "## 3. 실험"), L("AI 초안을 검토·채택했다는 기록", "logs/ai_usage.md", "실험 E1a–E9 예측 초안")],
         note="예측은 AI 초안을 본인이 하나씩 검토하고 생각과 일치해 채택. AI 사용 기록에 명시")
    EXP = [
        ("E1a", "Detector: Harris(고정 스케일) vs SIFT, 같은 descriptor, 인접 프레임 + 1.5/2/3× 축소",
         '"your Harris (at a fixed scale) vs. your SIFT detector, both with your descriptor — correct matches between adjacent frames, and between one frame and its copies downscaled by 1.5×, 2×, and 3×. The true correspondence of these pairs is known exactly; test_pairs.py builds them and scores your matches."',
         "⚠️", "src/experiments/e1a.py", "results/E1a", ["table_copies.md", "table_adjacent.md"], ["fig_copies_correct.png", "fig_adjacent.png"], "### E1a",
         "축소 복사본은 `test_pairs.correct_matches`로 정확 채점. 인접 프레임은 정답이 없어 손으로 찍은 5점 기준 H로 근사 판정(5/10 px) — 이 판정 방식이 본인 판단 항목"),
        ("E1b", "Improving SIFT: 강의 그대로에서 시작, 개선 하나씩(출처·동기·전후), 하나씩 제거, 효과 없던 것도",
         '"start from the descriptor exactly as in the lecture. On the downscaled pairs and on copies of one frame rotated by 15°, 30°, and 90°, find what limits it and add improvements one at a time — from the original paper or elsewhere, cited. For each, state the failure that motivated it and report correct matches and precision before and after. Then remove each improvement from your final version and report the change. Report improvements that did not help as well."',
         "⚠️", "src/experiments/e1b.py", "results/E1b", ["table_steps.md", "table_ablation.md", "table_diagnostics.md"], ["fig_baseline_vs_final.png", "fig_orientation_error.png"], "### E1b",
         "개선 후보·출처: " + L("sift_variants.py", "src/sift_variants.py", "IMPROVEMENTS = {") + ", 동기·유지 결정: " + L("experiments/e1b.json", "experiments/e1b.json", '"observed_failure"') + ". 인용 절 번호는 Lowe(2004) 원문과 대조함. 동기 문구는 AI 작성 — 본인 확인"),
        ("E2", "Ratio test: off/0.6/0.75/0.9 — 매칭 수, inlier ratio, 필요한 RANSAC 반복 수",
         '"off / 0.6 / 0.75 / 0.9 — number of matches, inlier ratio, RANSAC iterations needed"',
         "✅", "src/experiments/e2.py", "results/E2", ["table_ratio.md"], ["fig_matches_inliers.png", "fig_iterations.png"], "### E2",
         "이론값 N = ⌈log(1−p)/log(1−w⁴)⌉: " + L("required_iterations", "src/homography.py", "def required_iterations(")),
        ("E3", "Homography: 4점 모델 vs 전체 인라이어 refit × 정규화, 손으로 찍은 5점 재투영 오차",
         '"the 4-point RANSAC model vs. refitting on all inliers, with and without coordinate normalization — reprojection error on five check points you mark by hand for each pair"',
         "✅", "src/experiments/e3.py", "results/E3", ["table_conditions.md", "table_per_pair.md", "table_points.md"], ["fig_error_per_pair.png", "fig_error_summary.png"], "### E3", None),
        ("E4", "RANSAC: 20/100/500회 × τ = 1/3/10 px — 인라이어와 10회 분산",
         '"20 / 100 / 500 iterations and τ = 1 / 3 / 10 px — inliers, and variance over 10 runs"',
         "✅", "src/experiments/e4.py", "results/E4", ["table_conditions.md", "table_degenerate_check.md"], ["fig_inliers_mean.png", "fig_inliers_std.png", "fig_std_vs_iterations.png"], "### E4",
         "같은 seed 10개를 모든 조건에 사용, 분산은 `inliers_variance` 열"),
        ("E5", "Warping: forward vs inverse, nearest vs bilinear — hole 수",
         '"forward vs. inverse, nearest vs. bilinear — number of holes"',
         "✅", "src/experiments/e5.py", "results/E5", ["table_holes.md", "table_holes_per_frame.md"], ["fig_holes.png", "fig_zoom_holes.png"], "### E5",
         "hole 정의: " + L("count_holes", "src/warping.py", "def count_holes(")),
        ("E6", "Blending: α·I₁ + (1−α)·I₂, band 0/10/50/200 px/whole — seam visibility, ghosting",
         '"blend the overlap as α·I₁ + (1 − α)·I₂, with α falling linearly from 1 to 0 across a band centered at the middle of the overlap. Compare band widths of 0 (a hard seam: each pixel from one frame only), 10, 50, and 200 px, and the whole overlap as in class — seam visibility and ghosting"',
         "✅", "src/experiments/e6.py", "results/E6", ["table_bands.md", "table_per_pair.md"], ["fig_seam.png", "fig_ghost.png", "fig_zoom_crops.png"], "### E6",
         "지표 정의: " + L("blend_metrics", "src/blending.py", "def blend_metrics(") + " (대리 지표, 확대 그림과 함께 판단)"),
        ("E7", "Frame interval: every 5/15/30/60 — 쌍당 인라이어, 마지막 프레임 누적 오차",
         '"every 5 / 15 / 30 / 60 frames — inliers per pair, accumulated error at the last frame"',
         "⚠️", "src/experiments/e7.py", "results/E7", ["table_intervals.md", "table_pairs.md", "table_reference_chain.md"], ["fig_inliers_per_pair.png", "fig_inliers_mean.png", "fig_accumulated_error.png"], "### E7",
         "누적 오차의 정의(손으로 찍은 anchor 기준)는 직접 설계: " + L("ASSUMPTIONS E7 정의", "ASSUMPTIONS.md", "**E7 누적 오차") + ". 간격별 차이가 기준 불확실도 안이라 결론을 못 냄 — 해석 확인"),
        ("E8", "Reference frame: first vs middle — 끝 프레임 면적 늘어남, canvas 크기",
         '"first vs. middle — area stretch of the end frames, canvas size"',
         "✅", "src/experiments/e8.py", "results/E8", ["table_reference.md", "table_stretch_per_frame.md"], ["fig_stretch.png", "fig_panoramas.png"], "### E8",
         "면적 늘어남 정의: " + L("area_stretch", "src/warping.py", "def area_stretch(")),
        ("E9", "Parallax: Set 2에 같은 파이프라인 — 어디서·어떻게 깨지는지",
         '"run the same pipeline on Set 2 — where and how it breaks"',
         "✅", "src/experiments/e9.py", "results/E9", ["table_pairs.md"], ["fig_pair_00_layers.png", "fig_pair_01_layers.png", "fig_overlap_difference.png", "panorama_attempt.jpg"], "### E9", None),
    ]
    for eid, title, quote, status, code, rdir, tables, figs, rhead, note in EXP:
        flag = eid.lower()
        item(f"2.3-{eid}", title, 2, f"§2.3 {eid}", quote, status,
             impl=[F(code, code), L(f"`--{flag}` 플래그", "main.py", 'g.add_argument(f"--{e}"')],
             evidence=[F(t, f"{rdir}/{t}") for t in tables] + [F(f, f"{rdir}/{f}") for f in figs]
                      + [F("notes.md", f"{rdir}/notes.md"), F("설정·seed", f"{rdir}/config_used.json"), L(f"보고서 {eid}", RP, rhead)],
             check=f"`python main.py --{flag}`", note=note)
    item("2.3-CP", "Check points: 인접 쌍마다 손으로 5점, 겹침에 고르게, 추출 프레임 좌표, 지정 JSON", 2, "§2.3 Check points",
         '"For each pair of adjacent frames, pick five points by hand that show the same physical spot in both frames … spread across the region where the two frames overlap. … Use the extracted frames, not the original video, and choose the points yourself instead of taking them from your matches … The reprojection error of a homography H is the average distance in pixels between H applied to each point in the first frame and the point you marked in the second. Save the points as JSON, keyed by frame pair: {"0-1": [[x, y, x\', y\'], ...], ...}"',
         "✅",
         impl=[L("점 찍기 도구 (매칭 결과를 쓰지 않음)", "tools/annotate_checkpoints.py", "class AnnotatorGUI:"), L("재투영 오차 정의", "src/checkpoints.py", "def errors(H, pts):"), L("형식·위치 검증", "src/checkpoints.py", "def validate(")],
         evidence=[F("set1_default.json (3쌍 × 5점)", "data/checkpoints/set1_default.json"), F("확인용 overlay 그림", "data/checkpoints/set1_default_check"), F("set1_every60.json (E7 anchor, 6쌍 × 10점)", "data/checkpoints/set1_every60.json")],
         check="`python main.py --validate-checkpoints --frames set1_default`")

    w("## 2.4 Result Analysis and Discussion (PDF 3쪽)")
    w("")
    item("2.4-0", "결과를 표·그림으로 요약", 3, "§2.4 첫 문장",
         '"Summarize your experimental results in tables and figures, and discuss the following:"', "✅",
         evidence=[L("보고서 §3", RP, "## 3. 실험"), L("보고서 §4", RP, "## 4. 분석")])
    QS = [
        ("Q1", "단계별로 가장 잘 된 선택과 이유", '"Which choice at each step worked best on your data, and why do you think it did?"', "1. **가장 잘 된 선택"),
        ("Q2", "강의 예측과 다른 결과와 원인", '"Where did your results disagree with what the lectures would predict, and what explains the gap?"', "2. **강의 예측과 다른 점**"),
        ("Q3", "강의 밖에서 필요했던 것: 증상·추가한 것·출처·제거 시 변화", '"What else did you need that was not covered in class, beyond the SIFT improvements in E1b? For each such part of your code, state the symptom you observed, what you added, where you learned it, and what happens when you remove it."', "3. **강의 밖에서 필요했던 것**"),
        ("Q4", "Set 2가 실패하는 이유와 위반한 가정", '"Why does Set 2 fail, and which assumption of the homography model does it violate?"', "4. **Set 2가 실패하는 이유**"),
        ("Q5", "평면 파노라마 평가, 휴대폰과의 차이, 다음 시도", '"Is a planar panorama satisfactory? What does your phone do differently, and what would you try next?"', "5. **평면 파노라마는 만족스러운가**"),
    ]
    for qid, title, quote, pat in QS:
        ev = [L(f"보고서 §4 {qid}", RP, pat)]
        if qid == "Q3":
            ev += [L("강의 범위 밖 요소 표", "ASSUMPTIONS.md", "## 강의 범위 밖 요소"), F("퇴화 검사 on/off 측정", "results/E4/table_degenerate_check.md")]
        item(f"2.4-{qid}", title, 3, f"§2.4 {qid[1]}번째 질문", quote, "⚠️", evidence=ev,
             note="AI 초안. 본인이 설명할 수 있어야 함 (§4: 설명하지 못하면 감점)")

    w("## 3. Deliverables (PDF 3쪽)")
    w("")
    item("3-a", "최종 보고서 PDF, 10쪽 이하", 3, "§3 Final report",
         '"Final report (PDF, up to 10 pages): capture settings, pipeline overview, experiments, result analysis, a dated log of what failed and what you changed, and a record of your AI use"',
         "⚠️",
         impl=[F("보고서 원본 report.md", RP), F("PDF 변환 tools/build_report.py", "tools/build_report.py")],
         evidence=[F(f"report.pdf ({pages}쪽)", "report/report.pdf"), L("촬영 설정", RP, "## 1. 촬영"), L("파이프라인 개요", RP, "## 2. 방법"), L("실험", RP, "## 3. 실험"),
                   L("결과 분석", RP, "## 4. 분석"), L("날짜별 실패·수정", RP, "## 5. 날짜별 실패와 수정"), L("AI 사용 기록", RP, "## 6. 생성형 AI 사용 기록"), L("참고문헌", RP, "## 참고문헌")],
         check="`python tools/build_report.py` → 쪽수 출력",
         note="이름·학번이 `[[ ]]`로 비어 있음: " + L("보고서 첫 줄", RP, "[[이름]]"))
    item("3-b", "날짜별 실패·수정 기록", 3, "§3 Final report",
         '"a dated log of what failed and what you changed"', "✅",
         evidence=[F("logs/development_log.md (전체)", "logs/development_log.md"), L("촬영 후 기록", "logs/development_log.md", "## 촬영 후 기록"), L("보고서 §5 요약", RP, "## 5. 날짜별 실패와 수정")])
    item("3-c", "소스 코드: GitHub 링크, 단계별 함수, 실험마다 플래그 하나, README, requirements.txt", 3, "§3 Source code",
         '"Source code (GitHub repository link): one function per step, each experiment reproducible with a single command-line flag; include README and requirements.txt"',
         "✅",
         impl=[L("단계별 함수 표 (README 7절)", "README.md", "## 7. 구현 구조"), L("실험 플래그", "main.py", 'g.add_argument(f"--{e}"'), F("README.md", "README.md"), F("requirements.txt", "requirements.txt")],
         note="저장소: https://github.com/mingyu-gif/cv-term-project-panorama (2026-12-10 첫 업로드). 보고서 첫 줄에 링크 있음")
    item("3-d", "데이터: 원본 영상, 추출 프레임 + summary.json, 모든 실험 통계, check point JSON, 최종 파노라마", 3, "§3 Data",
         '"original videos (as a cloud-storage link if a file exceeds GitHub\'s limit), the extracted frames with the summary.json from extract_frames.py, the statistics of every experiment, the check points (JSON), and the final panoramas"',
         "✅",
         evidence=[F("원본 영상 (68 MB, 58 MB < 100 MB)", "data/videos"), F("추출 프레임 + summary.json", "data/frames"), F("실험 통계 results/", "results"),
                   F("check point JSON", "data/checkpoints"), F("최종 파노라마", "results/baseline/panorama.png")],
         note="GitHub는 50 MB 넘는 파일에 경고만 표시. 특징 캐시(results/_cache)와 합성 workspace는 .gitignore로 제외")

    w("## 4. Important Notes (PDF 3쪽)")
    w("")
    item("4-a", "내장 파노라마 사용 금지, 렌즈·줌 바뀐 영상은 재촬영", 3, "§4 첫째",
         '"Using the built-in panorama as input receives no credit. Footage in which the lens or zoom changed must be re-shot."', "✅",
         evidence=[L("촬영 기록 (1×, 변경 없음)", "logs/capture_record.md", "| 렌즈 |"), L("프레임 육안 확인 메모", "logs/capture_record.md", "추출 프레임을 육안으로")])
    item("4-b", "생성형 AI 사용 기록: 물은 것, 유지·변경과 이유, 본인이 찾은 AI 오류 ≥ 1", 3, "§4 둘째",
         '"Use of generative AI tools (ChatGPT, Claude, etc.) is permitted, but it must be documented in the report: what you asked, what you kept or changed and why, and at least one error you found in the AI\'s output."',
         "⚠️",
         evidence=[L("보고서 §6", RP, "## 6. 생성형 AI 사용 기록"), F("logs/ai_usage.md", "logs/ai_usage.md"), L("본인이 찾은 AI 오류 표", "logs/ai_usage.md", "## 3. 본인이 찾은 AI 출력의 오류"), F("AI에게 준 작업 지시서", "CLAUDE_CV_PROJECT_IMPLEMENTATION_BRIEF.md")],
         note="오류 2건은 본인이 실제로 발견한 것(점 이동량 안내 오류, 주석 도구 단축키 충돌). 표현과 범위를 본인이 확인")
    item("4-c", "기종과 촬영 설정(해상도, 흔들림 보정) 기록", 3, "§4 셋째",
         '"Record your phone model and its capture settings (resolution, and whether video stabilization was on) in the final report."', "✅",
         evidence=[L("보고서 §1", RP, "## 1. 촬영"), L("흔들림 보정 메모", "logs/capture_record.md", "- 흔들림 보정:")])
    item("4-d", "보고서의 모든 숫자를 코드·통계 파일로 재현", 3, "§4 넷째",
         '"Every number in the report must be reproducible from the submitted code and statistics files."', "✅",
         impl=[L("`--all-experiments`", "main.py", "if a.all_experiments:")],
         evidence=[F("results/ (실험별 table_*.csv, raw_*)", "results"), F("실행 요약", "results/all_experiments_summary.json")],
         note="E1a 기준 H 어긋남, E3 인라이어 잔차·점별 오차, E4 퇴화 검사도 결과 파일에 저장됨")
    item("4-e", "강의 밖 기법은 설명할 수 있어야 함", 3, "§4 다섯째",
         '"Using techniques beyond the lectures is not penalized; using them without being able to explain them will be penalized."', "⚠️",
         evidence=[L("강의노트 대조표", "ASSUMPTIONS.md", "## 강의노트 대조표"), L("강의 범위 밖 요소", "ASSUMPTIONS.md", "## 강의 범위 밖 요소"), L("E1b 개선별 설명·출처", "src/sift_variants.py", "IMPROVEMENTS = {")],
         note="본인 몫: 각 기법을 직접 설명할 수 있는지 확인")
    item("4-f", "Set 2 실패는 숨기지 말고 분석", 3, "§4 여섯째",
         '"Set 2 failing to stitch is expected. Analyze how it fails rather than trying to hide it."', "✅",
         evidence=[L("보고서 E9", RP, "### E9"), F("results/E9", "results/E9")])
    item("4-g", "남의 코드 참고 시 출처, 그대로 복사는 표절", 3, "§4 일곱째",
         '"If you reference others\' code, you must cite the source; verbatim copying will be treated as plagiarism."', "✅",
         evidence=[L("보고서 참고문헌", RP, "## 참고문헌")],
         note="외부 코드를 복사하지 않음(OpenCV 교차 검증은 테스트 전용). 참고한 문헌·문서는 참고문헌에 표기")

    w("## 5. 본인이 판단·확인해야 할 것 (⚠️ 항목 모음)")
    w("")
    w("| # | 항목 | 지금 정해 둔 것 | 바꾸려면 |")
    w("|---|---|---|---|")
    rows = [
        ("E1a 인접 프레임 판정", "손으로 찍은 5점 기준 H에서 5·10 px", "보고서 E1a 문단"),
        ("E1b 유지 개선", "scale_window, orient_interp, trilinear, clip, upsample, multi_orient", "`experiments/e1b.json`의 keep → `--e1b` → `--freeze-descriptor` → `--all-experiments`"),
        ("E1b 동기 문구", "측정값 기반, 일부 '가설' 표시", "`experiments/e1b.json`, 보고서 E1b 표"),
        ("최종 설정", "ratio 0.75, RANSAC 1000회·τ 3, 기준 frame 1, inverse+bilinear, band 50 px", "`config/pipeline.json` → `--all-experiments`"),
        ("해석·분석 5문항", "AI 초안", "보고서 §3·§4"),
        ("AI 사용 기록과 본인이 찾은 오류", "실제로 있었던 2건", "보고서 §6, `logs/ai_usage.md`"),
        ("저장소 포함 범위", "강의노트·과제 PDF·캐시·합성 workspace 제외, 합성 데모 결과 포함", "`.gitignore`"),
        ("선택: E9 근거리/원거리 점", "안 함", "`python main.py --annotate --frames set2_default --mode nearfar`"),
    ]
    for i, (a, b, c) in enumerate(rows, 1):
        w(f"| {i} | {a} | {b} | {c} |")
    w("")
    w("## 6. 아직 남은 것 (⬜)")
    w("")
    w("- [ ] 보고서의 `[[이름]]`, `[[학번]]` 채우기 → `python tools/build_report.py`")
    w("- [ ] 제출할 보고서 정하기: 저장소의 `report/report.md`는 지금 공유용 내용이고, 이전 제출용 원본은 `report/report_full.md`(컴퓨터에만 있음)")
    w("")
    (ROOT / "REVIEW_CHECKLIST.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"REVIEW_CHECKLIST.md written ({len(out)} lines)")


if __name__ == "__main__":
    build()
