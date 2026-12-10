# Claude 개발 작업 지시서 — 2026-2 Computer Vision Term Project

## 0. 임무와 완료 기준

당신은 이 폴더에 함께 제공된 `Computer Vision - Term Project(1).pdf`, `extract_frames.py`, `test_pairs.py`를 먼저 전부 읽고, 과제 조건을 빠짐없이 충족하는 **실행 가능한 Python 프로젝트 전체**를 직접 구현할 개발 에이전트다. 프로젝트는 **사용자가 아직 Set 1·Set 2 영상을 촬영하지 않은 상태**다. 목표는 지금 촬영 없이 할 수 있는 모든 작업(환경 준비, 알고리즘 직접 구현, 테스트, 비교 실험 코드, 재현 가능한 실행 명령, 수동 주석 도구, 결과/보고서 템플릿)을 실제로 완료하는 것이다. 촬영 후 사용자에게 남길 행동은 영상 두 개를 정해진 위치에 복사하고, 필수 수동 대응점을 표시하고, 준비된 명령을 실행하는 것뿐이어야 한다. 실제 영상에 의존하는 실험값/성공 여부는 절대 조작하거나 만들어 내지 말 것.

**과제 원문이 최상위 기준이다.** 이 지시서와 과제 PDF가 다르면 PDF를 따른다. 판단이 필요한 항목은 `ASSUMPTIONS.md`에 명시하고 테스트 가능한 방법으로 구현하라. 작업 계획만 출력하고 멈추지 말고 소스 파일을 생성·실행·수정·검증하여 결과를 남겨라. 영상이 없다는 이유로 개발을 중단하지 말고 합성 이미지/영상으로 end-to-end를 먼저 검증하라.

## 1. 교수 제공 파일을 정확히 활용하라

1. `extract_frames.py`는 **영상→프레임 추출, blur/shift 분석, 회전량/속도 추정, summary.json/manifest.csv 출력**에 사용한다. 코드를 복사하여 다시 만들지 말고 서브프로세스에서 기존 파일을 호출하는 통합 명령을 제공하라. `--set 2`는 Set 2 회전 검사 생략; 기본 `--overlap 0.6`; E7에는 `--every 5|15|30|60`; `-o`로 모두 별도 폴더를 지정. 이 파일은 출력 폴더 내 이전 `frame_*.jpg/png`를 제거하므로 결과가 서로 덮어쓰이지 않게 하라. `--long-side 1280` 기본이며 프레임 좌표와 수동 주석 좌표는 반드시 **추출 후 저장된 이미지 기준**으로 기록한다. iPhone HEVC/MOV 열기 실패 시 `--ffmpeg` 분기 및 ffmpeg 설치 안내.
2. `test_pairs.py`의 `downscaled_copy(gray, 1.5|2.0|3.0)`, `rotated_copy(gray, 15|30|90)`, `correct_matches(xy_a, xy_b, matches, T, tol=2)`를 **E1a/E1b 실제 채점**에 import하여 사용한다. 변환행렬 T는 원본→복사본 방향이며 `matches`는 `(K,2)` 특징점 index 쌍, xy는 `(N,2)` 픽셀 좌표다. `correct_matches`의 boolean 합은 정확한 매칭 수, 평균은 Precision이다(빈 matches는 Precision을 0 또는 NA로 처리하고 정의를 명시). 이미지와 대응점/기술자와 matcher는 **직접 구현한 함수**여야 한다. 제공된 스크립트의 `__main__`에 있는 `cv2.SIFT_create()`는 제공 파일 자체의 self-check에만 사용되며 실제 제출 파이프라인에서 절대 사용하지 말 것.
3. 사전 점검으로 `python test_pairs.py`와 `python extract_frames.py --help`를 실행해 결과를 기록하라. **중요:** `extract_frames.py`의 Set 1 sweep 경고는 `<40°` 또는 `>90°`에서만 발생하지만 실제 PDF 촬영 조건은 **60–80°**다. `summary.json`의 추정 sweep 값을 별도로 60–80° 기준 점검하는 `check_capture.py` 또는 동등 기능을 추가하라. 이 각도는 가정 화각과 phase correlation 기반 **추정치**일 뿐이며, 노출/초점 고정, 렌즈 변경 여부, 근거리 물체 등은 자동 검증되지 않는다. 사용자 수동 촬영 체크리스트를 남겨라.

## 2. 알고리즘 직접 구현 및 라이브러리 제한 (엄격)

NumPy를 이용해 매 단계 직접 구현한다. OpenCV 등은 과제에서 허용한 **이미지·영상 입출력, 색상 변환, 그리기**, NumPy `numpy.linalg` 선형대수에만 사용한다. `cv2.SIFT_create`, `cv2.goodFeaturesToTrack`, `cv2.cornerHarris`, `cv2.findHomography`, `cv2.BFMatcher`, `cv2.FlannBasedMatcher`, `cv2.warpPerspective`, `cv2.remap`, `cv2.Stitcher` 등 알고리즘 단계를 대체하는 함수는 제출 경로에서 사용 금지(자체 구현의 교차 검증용 별도 테스트는 결과·코드에서 명확히 분리). 제공 helper 내부의 cv2.resize/warpAffine 등은 **이미지 쌍 생성용 제공 평가 코드 안에서만** 그대로 둔다. 자체 파이프라인 구현을 편하게 하려고 내부를 금지 함수로 대체하지 말 것. 추가 외부 수치/비전 알고리즘 패키지도 지양. 성능 최적화는 NumPy vectorization/chunking으로 수행하고 메모리 및 실행시간을 의식하라.

반드시 다음 순서로 만들고 각 단계 독립 테스트를 작성:
1. `src/detection.py` — 직접 Harris 검출기(gradient, 구조 텐서, Harris response, threshold, NMS, 고정 scale)와 직접 SIFT 검출기(가우시안 스케일 공간 **최소 2 옥타브**, DoG, 3×3×3의 중심 제외 **26개 이웃**과 비교한 극값, 대비 임계값; keypoint x,y,scale 등 포함).
2. `src/description.py` — 강의/PDF 명세대로 기본 SIFT descriptor: 36-bin gradient histogram 주방향; 방향에 맞춰 회전한 16×16 window; 4×4 cell × 8-bin histogram = 128차원; unit-length L2 normalization. Scale 및 좌표계 일관성·경계 처리 보장. baseline은 향후 E1b 개선과 분리해 보존하고, 강의 노트가 동봉되어 있다면 그 내용도 확인. 강의 노트가 없으면 PDF 명세를 기준으로 구현하고 그 한계를 명시.
3. `src/matching.py` — 직접 nearest-neighbor와 2-NN ratio test(Off/0.6/0.75/0.9, empty/ties/insufficient descriptors 처리). `(K,2)` index pairs 반환; 대규모 NxM 거리행렬로 RAM 폭증하지 않도록 chunking 고려.
4. `src/homography.py` — normalized/non-normalized DLT `Ah=0`를 NumPy SVD로 직접 해결(좌표 정규화와 역변환 포함). 4점 중복/퇴화 샘플 검사; RANSAC에서 4쌍 무작위 샘플→H→픽셀 reprojection error→inliers→best model 선택→모든 inliers refit ON/OFF. seed, 반복수 20/100/500, tau 1/3/10px 설정 지원. H 방향(원본 프레임→다음 프레임)과 좌표 conventions 고정.
5. `src/chaining.py` — adjacent H의 행렬곱/필요한 inverse로 첫 번째·중간 기준 프레임 각각에 모든 프레임을 변환. 좌표 방향 unit test.
6. `src/warping.py` — **forward warping과 inverse warping, nearest와 bilinear interpolation 모두 직접 구현**. 원본→reference H, output canvas bounds/translation, 유효 픽셀 mask, 구멍 수 측정(이미지 밖의 배경은 제외). 배경의 실제 검은 픽셀을 hole로 오판하지 말 것.
7. `src/blending.py` — 영역 마스크 기반 alpha blending, 겹침 영역 중앙을 중심으로 alpha 1→0 선형 변화, width=0/10/50/200/whole overlap. 두 프레임 이상 순차 합성 및 hole/ghosting 평가 지원.
8. `src/evaluation.py`, `src/pipeline.py`, `main.py` — 각종 수치, 그림, JSON/CSV, config/seed/환경 metadata 자동 출력. Pairwise H와 chained H를 분리해 저장하며 이미지/배열 NaN/Inf/색상/크기 검증.

## 3. 평가 데이터·수동 주석 도구 사전 구현

`tools/annotate_checkpoints.py`처럼 사용자가 **각 사용 프레임 쌍에 직접** 동일한 물리 지점을 5쌍 클릭하여 기록할 수 있는 도구를 만들어라. 화면에 두 프레임과 좌표를 보여 주고 취소/수정/저장 지원. JSON 구조는 PDF대로 `{"0-1": [[x,y,x2,y2], ...], "1-2": [...], ...]}`; 프레임 세트/간격마다 별도 파일로 유지하거나 상위 구분을 명시. **추출된 프레임** 좌표 사용; 알고리즘 매칭 결과에서 자동 채점점을 뽑아 대체하는 행위 금지. GUI가 없는 환경에서는 저장할 이미지 및 JSON 수동 입력 대안을 제공하라.

E1a의 **실제 인접한 두 프레임**에는 `test_pairs.py`가 정확한 정답 H를 제공하지 않는다. 따라서 E1a의 인접 프레임 Correct Matches를 평가할 별도 **수동 검증 또는 독립적인 수동 기준 변환에 의한 근사 판정** 방식을 마련하고, 무엇이 진짜 정답인지/근사인지 정확히 구분해 보고하라. RANSAC inlier를 곧바로 ground-truth Correct Match라고 부르지 말 것. E3 수동 체크포인트는 평가 모델의 매칭 결과와 독립적으로 선정해야 한다.

E7의 “last-frame accumulated error” 계산 정의도 실험 전에 문서화하라. 예: 각 구간을 수동 주석 기반으로 얻은 독립 reference transform을 chain하고 최종 프레임의 고정 점들을 reference 좌표에 투영했을 때의 거리 차이를 측정하는 방법(이 역시 주석 기반 추정치임을 밝힘). 5/15/30/60에 대해 **동일한 물리적 시작·끝 범위**를 최대한 유지하고, 프레임 인덱스와 누적 H 경로를 기록하라. 수동 데이터가 없으면 해당 측정은 `requires_manual_annotation` 상태로 중지하고 숫자를 꾸미지 말 것.

## 4. E1a~E9 전체 실험 코드 — 각 실험 독립 실행 가능

**매 실험 필수:** 실험 전에 작성된 예측 기록(템플릿 제공, 실제 촬영 데이터 분석 전에 사용자 확정), 표 최소 1개, 그림 최소 1개, 수치 원본 JSON/CSV, 실행 설정·seed·해석 메모. 수치와 표/그림은 반드시 실제 실행 결과로 생성. 설명 문구에 추론과 실제 측정을 구분. 실험 코드가 `python main.py --e1a`, ... `--e9` **명령 하나**로 동작하도록 기본 경로·설정 제공. 영상/수동 주석이 아직 없으면 준비 상태 및 필요한 작업을 명료하게 출력.

- **E1a Detector:** 본인 Harris(고정 스케일) vs 본인 SIFT detector, 같은 자체 SIFT descriptor/matcher. 실제 adjacent frames 및 원본 vs 1.5×/2×/3× downscaled copies에서 Correct Matches 비교. 합성 복사본 채점에는 제공 `test_pairs.correct_matches` 사용.
- **E1b Improving SIFT:** PDF 명세를 구현한 불변 baseline부터 시작. 같은 원본 프레임, downscale 1.5×/2×/3×, rotation 15°/30°/90° 및 동일 matcher 설정으로 비교. 실제 관찰한 실패에 대해 문헌에 근거한 개선을 하나씩 더하고 `correct matches`와 `precision` 개선 전/후 기록; 최종 개선 버전에서 각 개선을 하나씩 제거하는 ablation; 효과 없는 시도도 기록. 출처 없는 방법/실제 불가능한 성능 수치 기재 금지. E1b 완료 후 E2~E9 기본 descriptor 버전 선택 및 고정.
- **E2 Ratio:** Off/0.6/0.75/0.9, matches, inlier ratio, **RANSAC iterations needed**. 필요 반복수 계산 시 목표 성공 확률 p(예: 0.99)와 사용 식 `ceil(log(1-p)/log(1-w^4))` 및 예외 처리 문서화. 실제 설정 반복수와 이론적으로 필요한 횟수 구분.
- **E3 Homography:** 4-point RANSAC 모델 vs all-inlier refitting × 좌표 정규화 ON/OFF의 4조건; **각 인접 프레임 쌍을 직접 표기한 검증점 5개**로 평균 reprojection error 계산.
- **E4 RANSAC:** iterations 20/100/500 × tau 1/3/10px = 9조건, **각 10회 반복**. 인라이어 수와 10회에 걸친 분산(평균과 표준편차도 가능). 매 조건 고정된 10개 서로 다른 seed로 공정 비교.
- **E5 Warping:** forward/inverse × nearest/bilinear = 4조건. 유효 변환 영역 내부의 holes 수와 시각화.
- **E6 Blending:** overlap 중심의 alpha band 0(하드 seam), 10, 50, 200px, whole overlap. seam visibility와 ghosting의 실제 확대 이미지/명시적 평가 방법. 임의 수치 만들지 말 것.
- **E7 Interval:** 원본 프레임 every 5/15/30/60, pairwise inliers와 마지막 프레임 accumulated error. 공통 마지막 프레임을 최대한 맞추고 다른 경우 명시. 추출할 때 `-o` 폴더 별도.
- **E8 Reference:** first vs middle; end-frame area stretch, canvas size. 면적 지표 정의를 문서화(예: 원본 모서리 사각형 면적 대비 투영 영역 면적).
- **E9 Parallax:** Set 2 같은 pipeline 실행, 실패 위치·형태를 그림과 표로 설명. `하나의 평면 호모그래피` 가정과 깊이별 변위의 충돌 분석. **실패 자체는 예상 결과**이며 억지로 성공시키거나 숨기지 말 것.

## 5. 폴더 구조·자동 실행·로그·보고서

권장 구조: 루트에 제공 PDF/두 `.py`, `main.py`, `README.md`, `requirements.txt`, `ASSUMPTIONS.md`; `src/` 구현; `tools/` 촬영 검사·주석·합성 데이터; `tests/` 단위/통합 테스트; `data/videos/{set1,set2}` 원본, `data/frames/{set1_default,set2_default,set1_every5,set1_every15,set1_every30,set1_every60}`; `data/checkpoints/`; `results/baseline,E1a,...,E9`; `logs/predictions.md,development_log.md,ai_usage.md`; `report/`의 10페이지 이하 보고서 목차·표/그림 자리표시자 및 지침.

반드시 다음 CLI를 구현하라(인자 명은 자유이나 README에서 일치해야 함):
- `python main.py --self-test` : 교수님 2개 파일 확인 + 구현의 단위/통합 테스트(또는 `pytest` 실행 연동).
- `python main.py --synthetic-demo` : 촬영 없이 합성 이미지 2~3장으로 전체 직접 구현 파이프라인 실행; 생성된 모자이크/출력 이미지와 핵심 중간 결과 저장. 테스트 이미지와 결과는 **실제 과제 촬영 데이터가 아님**을 명시.
- `python main.py --prepare-videos` : `data/videos/set1.mp4`, `set2.mp4` 등 존재 확인 후 기존 `extract_frames.py`를 적절한 `-o`, `--set 2`, `--every` 설정으로 호출. MOV 지원. 요약 JSON을 읽어 PDF의 실제 기준 확인 및 안내.
- `python main.py --annotate` : 필요한 프레임 쌍 표시하고 수동 체크포인트 저장/보정 UI.
- `python main.py --baseline` : 직접 촬영 Set 1의 최종 기본 파노라마.
- `python main.py --e1a` ~ `python main.py --e9` : 각 실험 독립 재현, 원본 수치와 표/그림 저장.
- `python main.py --all-experiments` : 촬영 데이터+수동 주석 및 실험 예측이 준비되면 E1a~E9 순서대로 실행, 빠진 항목을 사전 검증. E1b가 장시간/시도를 요한다면 별도 실험 결과의 세부 설정을 `experiments/` config에 기록하고 이를 일괄 호출.

Linux/Windows 현재 환경을 검사하여 가상환경 생성, Python 패키지 설치, ffmpeg 필요 여부 확인 및 적정 실행법을 README에 안내하라. 강의 외 개선을 만들 때는 기록 파일에 **발견한 증상→추가 기술→출처→제거 시 변화** 기록 방법을 준비하라. `development_log.md`에는 실제 날짜·문제·수정·테스트 결과를, `ai_usage.md`에는 AI 지시/채택/변경 이유/사용자가 검증해야 할 오류를 기록할 수 있는 템플릿을 만들어라. AI 오류를 일부러 가짜로 만들지 말고 실제 발견한 오류를 사용자가 기록하도록 표시. 최종 PDF 최대 10페이지, 촬영 설정(기종·해상도·안정화 여부), 분석 다섯 질문, 실험 E1a~E9마다 최소 그림 하나 표 하나, GitHub 링크·README·requirements·동영상·summary.json·checkpoint JSON·통계·파노라마 필수라는 조건을 README의 최종 체크리스트에 그대로 반영하라.

## 6. 테스트·품질 요구

촬영 전 **코드로 검증 가능한 사항**을 실제 실행하여 기록:
- 현재 환경 정보, `test_pairs.py` self-check 및 `extract_frames.py --help` 성공.
- 자체 합성 이미지(모서리/텍스처/비대칭 배치) 생성, Harris·SIFT 검출 비어 있지 않음, descriptor 크기 128 및 노름 정상; 축소·회전 복사본에서 `correct_matches` 채점이 작동함.
- 노이즈 없는 4+ 대응점에서 DLT 정답 H 회복, 좌표 정규화/역변환 일치, 외란·outliers 포함 RANSAC inlier/refit 검증, degenerate 입력 안전 처리.
- chained H 방향 확인(합성과 inverse), warping에 identity/translation/rotation을 넣어 경계 및 유효 mask 확인, bilinear 보간, blending band 0/10/50/200/whole 극한값 테스트.
- `--synthetic-demo`가 오직 직접 구현한 pipeline으로 결과 이미지를 생성하며 결과물에 실행 설정·seed 기록.
- 필요 없는 무거운 도구를 임의로 설치하거나 기존 환경/파일을 파괴하지 말고, 외부 `cv2` 금지 함수를 제출 pipeline에 사용했는지 코드 검사. 원본 제공 코드 수정하지 말고 wrapper 및 별도 파일에서 구현.
- SIFT가 CPU에서 지나치게 느리면 과제 명세를 훼손하지 않는 NumPy 최적화를 사용하고 시간·메모리/축소 등 trade-off 기록. 최종 숫자·보고서 결과를 합성 이미지 성적으로 채우지 말 것.

## 7. 촬영 전 작업 완료 시 최종 사용자 전달 형식

완성했다고 말하기 전에 다음을 실제 확인하라. 최종 응답에는 **(A) 생성·수정된 코드 경로**, **(B) 실행 완료된 검증 명령과 실제 출력/성공·실패**, **(C) 아직 촬영 때문에 실행하지 못한 부분**, **(D) 촬영 시 준수할 조건**, **(E) 영상 업로드 후 사용자가 입력할 명령 순서**, **(F) 수동으로 표시해야 할 체크포인트와 분석·보고서 작업**을 간결하고 정확하게 정리하라.

영상 촬영 규정: Set 1 한자리에서 한 방향으로 초당 10° 미만으로 총 60~80° 회전, Set 2 같은 장면에서 옆으로 2~3m 이동하면서 1m 이내 물체가 시야에 포함, 둘 다 스마트폰 메인 1×, 가로, 4K 또는 1080p, 30fps, 노출·초점 잠금; 렌즈/줌 변경 금지. 스마트폰 기종과 흔들림 보정 활성화 여부 수동 기록. `summary.json`의 추정치로 실제 촬영 충족 여부를 단정하지 말 것.

반드시 **실제 소스코드 완성 → 테스트 실행 → 실패 수정 → 다시 테스트**의 순환을 끝낸 뒤 결과를 보고하라. 더 만들 수 있는데 빈 파일이나 TODO만 남기는 방식으로 마무리하지 마라. 단, 사람에 의한 수동 주석·실제 동영상·실제 실험 관찰·논문 인용 검증 등 현재 불가능한 것은 명확하게 준비 필요 상태로 남겨라.
