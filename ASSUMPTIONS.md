# ASSUMPTIONS — 판단이 필요했던 항목과 정의

과제 PDF(`Computer Vision - Term Project(1).pdf`)가 최상위 기준이고, baseline 구현은 **강의노트**
(`Lecture 6 Feature Descriptors`, `Lecture 7 Panorama`)를 따른다. 둘 다 정하지 않은 세부 사항만 아래처럼
정했고, 모두 설정 파일이나 상수에서 바꿀 수 있다. 보고서에 옮길 때는 **본인이 이해하고 동의한 것만** 쓸 것.

## 강의노트 대조표 (2026-11-21 대조, 슬라이드 번호)

| 단계 | 강의노트 | 구현 (baseline) |
|---|---|---|
| Harris | L6 s53–58: Sobel 미분, M을 가중치 w(균일/가우시안)로 합산, R = det − α·trace² (α 0.04–0.06), R 임계값, NMS | Sobel, 가우시안 w(σ=2), α=0.04, R > 0.01·max R, 7×7 NMS |
| SIFT 스케일 공간 | L6 s72: σ를 k배씩 n회(예: k=√2, n=4), s77: 옥타브당 Gaussian 5장·DoG 4장, 2배 다운샘플 반복(예: 5회) | k=√2 (옥타브당 2간격), Gaussian 5장·DoG 4장, 2배 데시메이션, 옥타브 수는 영상 크기로(1280×720에서 6개 = 다운샘플 5회) |
| SIFT 극값 | L6 s78: 26 이웃과 비교한 극값 (+ PDF: 대비 임계값) | 26 이웃보다 엄격히 큰/작은 점, \|D\| > 0.015 |
| 주방향 | L6 s86–87: 선택된 스케일에서 16×16 창의 방향, 10° bin 크기 히스토그램의 peak | 16×16 창(가중 없음), 36-bin 크기 히스토그램, peak bin 중심 |
| 회전 | L6 s88: peak를 빼서 방향을 0으로(그림: 창 자체를 회전) | 샘플 격자를 주방향만큼 회전 + 방향에서 peak 빼기 |
| Descriptor | L6 s90–91: 4×4 sub-region × 45° bin 크기 히스토그램 → 128차원, f/‖f‖ | 동일, hard binning |
| 매칭 | L6 s94–95: 최소 거리, 비율 ‖f−f′*‖/‖f−f′**‖ < 임계값 (Lowe's ratio test) | 동일 |
| Homography | L7 s39–41: Ah = 0, ĥ = AᵀA의 최소 고유값 고유벡터, 8 자유도 | `eigh(AᵀA)`의 최소 고유벡터, H[2,2]=1 |
| RANSAC | L7 s52–58: 무작위 4쌍 → h → 거리 < 임계값인 인라이어 수 → 최다 인라이어 h | 동일 (동수면 먼저 찾은 것) |
| Warping | L7 s30–35: forward(splatting, overlap·hole 문제), inverse(H⁻¹ + 보간) | forward nearest/bilinear splatting, inverse nearest/bilinear |
| Blending | L7 s36: α map, αI1 + (1−α)I2 | 동일 (band 정의는 PDF E6) |

## 강의 범위 밖 요소 (과제 2.4 세 번째 질문용 목록)

강의에 없지만 **과제 PDF가 요구**하는 것: 2장 초과 chaining과 기준 프레임 선택, 좌표 정규화(E3, PDF 힌트),
인라이어 전체 refit(E3, PDF 힌트), α band 폭(E6), check point 재투영 오차, E1b의 개선들(출처 인용 필수).

강의에도 PDF에도 없지만 구현에 들어간 것 — 보고서에서 설명할 수 있어야 한다:
| 요소 | 위치 | 왜 필요한가 | 빼면 |
|---|---|---|---|
| RANSAC 퇴화 표본(중복·일직선) 검사 | `homography.degenerate_samples` | 4점 중 3점이 일직선이면 h가 정해지지 않음 | 그 표본에서 무의미한 h가 나오나 인라이어가 적어 대개 선택되지 않음 |
| H 부호를 det>0으로 맞추기, canvas 자르기 | `homography.orient_H`, `warping.compute_canvas` | 기준 프레임이 first일 때 60–80° 끝 프레임이 기준 영상면 뒤로 넘어감(E8) | 무한/뒤집힌 투영, 메모리 폭주 |
| hole 판정용 footprint와 1 px 침식 | `warping.count_holes` | 검은 물체를 hole로 오판하지 않고, 사각형 경계 계단 제외 | 경계 픽셀이 hole로 세어짐 |
| 겹침 영역의 선 단위 중앙 계산 | `blending.band_alpha` | PDF의 "band centered at the middle of the overlap"을 원근 변형된 겹침에 적용 | — (정의 자체) |
| σ0 = 1.6, 입력 블러 0.5 가정 | `detection.DEFAULT_SIFT` | 강의는 σ 값을 정하지 않음 → Lowe(2004) 값 | 다른 값이면 키포인트 스케일이 달라짐 |
| E6 seam/ghost 지표, E7 bootstrap | `blending.blend_metrics`, `experiments/e7.py` | 평가를 수치로 남기기 위한 대리 지표 | 그림만으로 판단 |

## 0. 데이터와 결과의 구분
- `synthetic_workspace/`, `results/synthetic_demo/`, `tests/`의 이미지·수치는 **합성 데이터**로 코드가 맞게
  동작하는지 확인하기 위한 것이다. 과제 실험 결과가 아니며 보고서의 실험 수치로 쓰면 안 된다.
  합성 workspace의 모든 표/그림에는 `SYNTHETIC DATA` 경고가 찍힌다.
- 합성 workspace의 check-point JSON은 정답 호모그래피에서 계산한 것(0.5 px 노이즈 추가)이다.
  실제 과제의 check point는 **사용자가 직접 클릭**해야 하며, 코드는 그것을 만들거나 매칭 결과에서
  뽑지 않는다(과제 2.3).
- 수동 데이터가 없으면 해당 측정은 `requires_manual_annotation` 상태로 남고 숫자를 만들지 않는다.

## 1. 좌표계와 방향
- 픽셀 중심이 정수 좌표: 픽셀 (행 r, 열 c) = 점 (x=c, y=r). `test_pairs.py`와 같은 규약. 유효 샘플 영역은
  `0 ≤ x ≤ W−1, 0 ≤ y ≤ H−1`.
- 모든 좌표(특징점, check point, H)는 **`extract_frames.py`가 저장한 프레임**(긴 변 1280 px) 기준.
- 호모그래피 방향: 인접 쌍 (i, i+1)의 `H_i`는 frame i → frame i+1 (`p_{i+1} ~ H_i p_i`).
  `pairwise_H.json`과 `chained_H.json`(frame j → reference)을 분리 저장한다.
- 부호: H와 −H는 같은 사상이지만 "기준 평면 앞/뒤" 판단에는 부호가 필요하다. 물리적으로 스케일된 H는
  `det(H) > 0`이다(회전: det(KRK⁻¹)=1, 두 카메라가 같은 쪽에서 보는 평면: det ∝ 1 + nᵀRᵀt/d > 0).
  warping은 det>0으로 부호를 맞춘 뒤 w ≤ 0인 점을 "기준 평면 뒤"(투영 불가)로 처리한다.
  RANSAC과 재투영 오차는 부호와 무관하게 |w|≈0만 제외한다.

## 2. 검출기
- **SIFT (baseline = 강의 L6 s72–78 + PDF)**: σ가 k = √2씩 커지는 스케일 공간(옥타브당 2간격, Gaussian
  5장·DoG 4장 — 강의 예시 "k=√2, n=4"), σ0 = 1.6, 입력 영상의 기존 블러 0.5 가정(강의에 값 없음 → Lowe 2004),
  옥타브 수는 최소 변이 16 px가 될 때까지(**최소 2 옥타브 강제**). 다음 옥타브는 σ=2σ0 영상을 2배 데시메이션.
  극값은 26 이웃 모두보다 **엄격히** 크거나 작은 점, 대비 임계값은 이산 DoG 값 `|D| > 0.015`(영상 [0,1];
  강의에 값 없음. Lowe의 0.03은 보간된 값 기준, OpenCV는 0.04/s). 경계 5 px 제외.
  Lowe의 옥타브당 3간격(`s3_sampling`), 서브픽셀 보정, edge 제거, 영상 2배 확대는 E1b 개선 후보.
  (합성 검증 메모: k=√2에서는 스케일 샘플링이 성겨 일부 쌍의 H 정확도가 3간격보다 낮게 나왔다 — E1b에서
  실제 데이터로 확인할 것.)
- **Harris (고정 스케일, 강의 L6 s53–58)**: Sobel 미분, 2차 모멘트 행렬 M을 가우시안 가중치 w(σ=2.0)로 합산,
  `R = det − 0.04·trace²`, `R > 0.01·max R`, 7×7 NMS, 경계 8 px. 같은 SIFT descriptor로 기술하기 위해
  모든 Harris 점에 고정 스케일 σ = 1.6(원본 해상도, 16×16 window 간격 1 px)을 준다.

## 3. Descriptor (강의 L6 s86–91)
- 주방향: 키포인트의 옥타브/레벨 가우시안 영상에서 **16×16 창**(샘플 간격 1 옥타브 픽셀)의 그래디언트 방향을
  10° bin 36개의 **크기 가중** 히스토그램으로 모으고 **최대 bin의 중심**을 주방향으로 쓴다(가우시안 가중 없음,
  보간 없음, 보조 방향 없음). Lowe(2004 §5)의 가우시안 원형 창(σ=1.5×스케일)은 E1b 후보 `orient_gauss`.
- 회전: 16×16 샘플 격자를 주방향만큼 회전해 놓고(강의 s88 그림), 그 위치의 그래디언트를 **bilinear 보간**
  (강의 L7 inverse warping의 보간)으로 얻으며, 그래디언트 방향에서 peak를 뺀다.
- 4×4 sub-region × 8-bin(45°) 크기 히스토그램, **hard binning**, 샘플 가중 없음 → 128차원 → f/‖f‖.
  그래디언트가 전혀 없는(0 벡터) descriptor는 버린다. 창이 영상 밖으로 나간 샘플은 0으로 기여.

## 4. 매칭
- 유클리드 거리, 최근접 이웃, `d1 < r·d2`(엄격). `off`는 비율 검사 없이 최근접 이웃 전부.
- 빈 입력 → 매칭 0개. 비율 검사에서 B의 descriptor가 1개뿐이면 두 번째 이웃이 없으므로 매칭 0개.
  동률은 낮은 인덱스(argmin); d1 = d2면 r<1에서 거절.
- 거리 행렬은 2048행 단위로 나누어 계산(메모리 제한).
- **Precision = correct / matches**, 매칭이 0개이면 정의되지 않으므로 `None`(표에는 `-`)으로 둔다.

## 5. DLT와 RANSAC
- DLT: 대응점당 2행의 A(2N×9), **AᵀA의 최소 고유값 고유벡터**(강의 L7 s41; `numpy.linalg.eigh`).
  A의 SVD 최소 특이벡터와 수학적으로 같지만 AᵀA는 조건수가 제곱된다: 정규화 없이 픽셀 좌표로 풀면
  cond(AᵀA) ≈ 10¹³(정규화 시 ≈ 10), 오차 없는 데이터에서도 H의 상대오차가 10⁻¹⁴ → 10⁻⁶ 수준으로 커진다
  (과제 힌트 "pixel coordinates in the hundreds"). 정규화 ON이면 Hartley 정규화(중심 원점, 평균 거리 √2) 후
  `H = T2⁻¹ Ĥ T1`. 결과는 H[2,2]=1로 스케일. E3 표의 `cond_AtA_refit`이 이 값.
- 4점 표본: 중복점 또는 세 점이 거의 일직선(삼각형 면적 < 10⁻³ × 표본 크기²)이면 퇴화 — **반복 1회로 세되**
  모델은 만들지 않는다.
- 인라이어: 순방향 재투영 오차 `‖π(H p) − p'‖ < τ`(강의 L7 s55). 최다 인라이어 모델 선택, 동수면 먼저 뽑힌 것.
- refit: 최고 표본 모델의 인라이어 전체로 DLT를 **한 번** 다시 풀고 인라이어를 다시 센다.
  정규화 플래그는 4점 풀이와 refit에 모두 적용.
- seed: `numpy.random.default_rng(seed)`. 같은 seed → 같은 표본 순서(조건 간 공정 비교).
- 필요 반복 수(E2): `N = ceil(log(1−p) / log(1−w⁴))`, w = 인라이어 비율 추정치. w ≤ 0 → ∞, w ≥ 1 → 1,
  w⁴가 너무 작아 log(1−w⁴)=0이면 ∞. 이론값이며 실제 설정 반복 수와 다르다. 경험값은 `iters_to_95`:
  RANSAC 진행 중 "지금까지 최고 4점 모델"의 인라이어 수가 그 실행의 최종값의 95 %에 처음 도달한 반복 번호
  (10개 seed의 중앙값). 최종 최고 표본이 뽑힌 반복 번호 자체는 쓰지 않는다 — 비슷하게 좋은 표본이 많으면
  균일하게 흩어져 의미가 없다(합성 검증에서 모든 ratio가 ≈1000으로 나와 폐기).

## 6. Chaining, canvas
- 기준 프레임: `first`=0, `middle`=⌊(n−1)/2⌋. 기본값 `middle`(`config/pipeline.json`의 `reference`).
- `H_{j→r}`: j<r이면 인접 H의 곱, j>r이면 역행렬의 곱. 중간에 추정 실패(None)가 있으면 그 너머의 프레임은
  배치하지 않고 기록한다.
- canvas = 모든 프레임 경계를 투영한 bounding box. 일부가 기준 평면 뒤로 가거나(무한) 한 변이
  `canvas.max_side`(12000 px)를 넘으면 기준 프레임 주위로 잘라 그리고 `clipped`/`unbounded`로 기록.
  E8의 canvas 크기는 자르기 **전** 값(무한이면 inf)을 보고한다.

## 7. Warping과 hole (E5)
- inverse: canvas 픽셀 → (T H)⁻¹ → 원본 좌표가 [0,W−1]×[0,H−1] 안이면 nearest/bilinear 샘플.
- forward: 원본 픽셀 → T H → nearest는 가장 가까운 canvas 픽셀에, bilinear는 주변 4픽셀에 가중치로
  누적(splatting) 후 가중치 합으로 나눔.
- footprint = inverse 사상이 원본 안에 떨어지는 canvas 픽셀(inverse warping이 채우는 영역과 동일).
- **hole = footprint를 1 px 침식한 영역 안에서 값이 하나도 기여되지 않은 픽셀.** 색이 아니라 커버리지
  마스크로 판정하므로 실제 검은 물체는 hole이 아니다. 침식은 사각형 경계의 1-px 계단 효과를 제외하기 위함
  (`experiments/e5.json`의 `hole_margin`).

## 8. Blending (E6)
- 두 프레임의 투영 중심 c1→c2 방향을 u, 겹침 픽셀의 위치 t=(p−c1)·u, 선 번호 s=round((p−c1)·u⊥).
  선 s마다 겹침 구간 [t_lo, t_hi]의 가운데 t_mid.
- band 0: t < t_mid면 α=1, 아니면 0(각 픽셀은 한 프레임에서만). band b: α = clip(0.5 − (t−t_mid)/b, 0, 1)
  (겹침 구간으로 잘림 — 겹침이 b보다 좁으면 경계에서 α가 0/1에 도달하지 못함). whole: α=(t_hi−t)/(t_hi−t_lo).
  결과 = α·I1 + (1−α)·I2. 여러 프레임은 순서대로 합성(I1=지금까지의 합성 결과, c1=이전 프레임 중심).
- 최종 파노라마의 band는 E6 결과로 **50 px**(`config/pipeline.json`, 2026-11-24): hard seam의 경계 계단이 사라지고
  고스트는 whole overlap의 1/15. (실험 전 기본값은 whole overlap이었다.)
- 지표(대리 지표이므로 반드시 확대 crop과 함께 판단):
  - `seam_excess_grad`: 경계선(|t−t_mid| ≤ 1.5 px) 위에서 합성 결과의 평균 |∇B| − (|∇I1|+|∇I2|)/2의
    평균. 0보다 크면 합성이 원래 없던 경계를 만든 것(seam이 보임).
  - `ghost_mean`: 겹침 영역 평균 4α(1−α)|I1−I2|(휘도). 정렬이 어긋난 내용을 섞을수록 커짐(이중 상).
    `ghost_area_px`: 그 값이 0.05를 넘는 픽셀 수.
  - `misalign_mean`(평균 |I1−I2|), `exposure_diff`(평균 밝기 차)는 band와 무관한 맥락 정보.

## 9. 실험별 정의
- **E1a**: 축소 복사본은 `test_pairs.downscaled_copy` + `correct_matches(tol=2)`로 **정확한 정답** 채점.
  실제 인접 프레임은 정답 H가 없다 → 그 쌍의 수동 check point 5개만으로 맞춘 기준 H(정규화 DLT)에서
  `tol` px(2/5/10, 기본 5) 이내인 매칭 수를 `approx_correct`(**근사**)로 보고하고, 기준 H의 자체 정확도로
  5점 최소제곱 적합의 잔차(`ref_H_fit_residual_px`)를 함께 보고한다. (5점 leave-one-out은 매번 4점 최소
  적합이 되어 세 점이 거의 일직선이면 수십 px로 불안정하므로 표에서 뺐고 raw에만 남긴다.)
  `--validate-checkpoints`는 거의 일직선인 세 점, 잔차가 3 px를 넘는 쌍(잘못 찍은 점 의심)을 알려 준다. RANSAC 인라이어는 `ransac_inliers_NOT_GT`로 따로 표기하며 정답이라고
  부르지 않는다. E1a는 E1b 이전 실험이므로 기본 descriptor는 강의 baseline(`experiments/e1a.json`의
  `descriptor_improvements: []`). 보조 표로 두 검출기의 키포인트 수를 같게(top-N) 맞춘 결과도 저장.
- **E1b**: 같은 프레임(기본: set1_default 가운데), 같은 축소/회전 쌍, 같은 matcher(ratio 0.75). 후보를
  정해진 순서로 하나씩 추가 → 전/후 correct·precision. 유지 여부는 `experiments/e1b.json`의 `keep`
  (사용자 결정)이 우선, 없으면 자동 규칙: 6쌍 correct 합이 이전보다 max(1, 1%) 이상 늘고 평균 precision이
  0.02 넘게 떨어지지 않으면 유지. 최종 버전에서 하나씩 제거(ablation). 동기가 된 **관찰된 실패**는 사용자가
  진단 표/그림을 보고 `observed_failure`에 직접 쓴다(코드가 생성하지 않음). 출처는 `src/sift_variants.py`
  — 인용 전 논문 원문에서 절 번호 확인 필요.
- **E2**: 인라이어 비율은 2000회 RANSAC(10 seed, 중앙값)으로 추정.
- **E3**: 같은 seed에서 정규화 ON/OFF 각각 RANSAC 1회, 4점 모델=최고 표본, refit=그 인라이어 전체.
  10 seed 평균. 오차 = 쌍마다 5개 check point의 평균 `‖π(H(x,y)) − (x',y')‖`.
- **E4**: 9조건 × 같은 10 seed. τ가 다르면 인라이어 수 자체를 직접 비교할 수 없으므로 공통 3 px 기준
  인라이어 수도 함께 보고. refit/정규화는 pipeline 설정.
- **E7 누적 오차(실험 전 정의)**: 네 추출 모두 영상 프레임 0에서 시작하고 60의 배수 프레임(anchor)을 공통으로
  포함한다. 공통 마지막 프레임 L = `set1_every60`의 마지막 프레임으로 모든 간격을 자른다. 각 간격의 추정 사슬
  `H_est(L→0)`과, anchor 쌍마다 수동 check point로 맞춘 기준 H를 이은 `H_ref(L→0)`을 비교한다.
  마지막 프레임의 고정점 p(마지막 anchor 쌍의 수동 점 + 5×5 격자)에 대해
  `err_last = ‖π(H_ref⁻¹ H_est p) − p‖`(마지막 프레임 픽셀). frame 0 좌표에서의 거리는 쓰지 않는다:
  60–80° sweep에서는 마지막 프레임이 frame 0 영상면 뒤로 일부 넘어가 정의되지 않거나 극단적으로 확대된다.
  기준 사슬도 주석 오차가 누적되는 **추정치**다. 그 불확실도는 bootstrap으로 함께 보고한다: 수동 점에
  클릭 잡음(기본 σ = 1 px)을 200번 더해 기준 사슬을 다시 만들고 같은 오차를 잰 중앙값/90 %값. 간격 사이의
  차이가 이보다 작으면 주석으로는 구분되지 않는다는 뜻이다 — anchor 쌍에 점을 8–10개 찍으면 줄어든다.
  `set1_every60.json`이 없으면 `requires_manual_annotation`.
- **E8**: area stretch = 프레임 외곽(픽셀 가장자리) 사각형을 기준 프레임에 투영한 면적 / 원래 면적(W·H).
  모서리 일부가 기준 평면 뒤로 가면 inf(무한). canvas 크기는 자르기 전 bounding box.
- **E9**: 단일 H의 인라이어/아웃라이어 공간 분포, 아웃라이어에 두 번째 RANSAC(두 번째 평면 검사), 매칭점
  이동량 분포, 단일 H로 정렬한 겹침 차이 영상. 선택 사항으로 수동 near/far 점
  (`data/checkpoints/set2_default_nearfar.json`). 실패는 예상 결과이며 숨기지 않는다.

- **Set 2 프레임 수**: `extract_frames.py --set 2`(기본 overlap 0.6)는 위상상관으로 잡은 *지배적* 이동(대개 배경)
  기준으로 프레임을 고르므로, 2–3 m 걷기에서 양 끝 두 장만 남을 수 있다. 그러면 근거리 물체가 한 쌍의 두
  프레임에 모두 보이지 않을 수 있다. 이때는 `--prepare-videos --only set2_default --set2-overlap 0.9`로
  다시 추출한다(합성 workspace는 0.95 사용). 기본값은 제공 스크립트의 0.6 그대로다.

## 10. 촬영 검사
- `extract_frames.py`는 Set 1 sweep이 40° 미만/90° 초과일 때만 경고하지만 과제 2.1은 60–80°이므로
  `src/capture.py`가 summary.json을 60–80°, p90 속도 < 10°/s, 1080p 이상, 가로, 30 fps 기준으로 다시 검사한다.
  각도/속도는 가정 화각(기본 70°)과 위상상관으로부터의 **추정치**이며 충족을 증명하지 않는다.
  노출·초점 고정, 1× 렌즈, 줌 변경, 흔들림 보정 여부는 파일로 확인할 수 없어 수동 체크리스트로 남긴다.

## 11. 성능 trade-off
- 모든 필터는 분리형 shift-and-add(NumPy), 극값 검출은 26방향 비교의 벡터화, 매칭은 행 단위 청크,
  RANSAC은 256개 표본씩 배치 고유값 분해(AᵀA), warping은 행 청크와 프레임 bounding box 단위 패치로 메모리를 제한한다.
  1280×720 프레임 기준 SIFT 검출+기술 ≈ 0.2–1 s(개선 옵션에 따라). 영상 축소는 `extract_frames.py`의
  `--long-side 1280` 그대로 쓰며 추가 축소는 하지 않는다.
- 특징은 `results/_cache/features/`에 캐시(영상 내용 해시 + 설정 + 소스 코드 해시가 키)되므로 코드나 설정이
  바뀌면 자동으로 다시 계산된다.
