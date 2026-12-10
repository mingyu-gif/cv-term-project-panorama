# [보고서 템플릿] 2026-2 Computer Vision Term Project — 스마트폰 영상 파노라마

> 최종 PDF **10쪽 이하**. 아래 `[[...]]`는 자리표시자이며 **본인의 실제 데이터 결과**로 채운다.
> 표와 그림은 `results/<실험>/table_*.md`, `fig_*.png`에서 가져오고, 모든 수치는 제출한 코드/통계 파일로
> 재현 가능해야 한다. 합성 데이터(`synthetic_workspace/`, `results/synthetic_demo/`) 결과는 쓰지 않는다.
> 각 실험은 **예측(실행 전) → 결과(그림 1 + 표 1 이상) → 해석(예측과의 차이 설명)** 순서.
> 측정한 사실과 추론을 문장에서 구분할 것.

이름 / 학번: [[ ]]  GitHub: [[저장소 링크]]  데이터(영상) 링크: [[클라우드 링크]]

## 1. 촬영 설정 (≈ 0.3쪽)
| 항목 | Set 1 | Set 2 |
|---|---|---|
| 기종 | [[ ]] | [[ ]] |
| 해상도 / fps | [[ ]] | [[ ]] |
| 흔들림 보정 | [[켬/끔]] | [[ ]] |
| 노출·초점 고정, 1× 렌즈 | [[ ]] | [[ ]] |
| summary.json: 추정 sweep / 속도 p90 / 유지 프레임 수 | [[ ]] | — / [[ ]] |
- 재촬영 여부와 이유: [[ ]]  (근거: `data/frames/*/capture_check.json`)

## 2. 파이프라인 개요 (≈ 1쪽)
- 단계별 함수(README 7절 표)와 핵심 설정(`config/pipeline.json`): 검출 [[ ]], 기술 [[E1b 최종 버전]],
  ratio [[ ]], RANSAC [[반복/τ/refit/정규화]], 기준 프레임 [[ ]], warping [[ ]], blending [[ ]]
- 좌표/방향 규약: H는 frame i → i+1, chaining은 기준 프레임으로 (ASSUMPTIONS 1·6절)
- 최종 파노라마: `results/baseline/panorama.png` [[그림]]

## 3. 실험 (≈ 6쪽, 실험당 그림 ≥ 1, 표 ≥ 1)
각 실험 공통 서식:
- **예측** (logs/predictions.md에서 인용, 작성일 포함): [[ ]]
- **결과**: [[표: results/Ex/table_*.md]]  [[그림: results/Ex/fig_*.png]]
- **해석**: 결과가 예측과 같/다른 이유를 강의 개념으로 설명. 추론은 추론이라고 표시.

### E1a Detector — Harris vs SIFT
- 축소 복사본은 `test_pairs.correct_matches`로 정확히 채점, 인접 프레임은 수동 check point 기반 **근사**
  (기준 H의 fit residual 함께 보고). RANSAC inlier는 정답이 아님을 명시.
### E1b Improving SIFT
- baseline(강의 명세) → 개선 하나씩: **관찰한 실패 → 추가한 개선 → 출처 → 전/후 correct·precision**
- ablation 표(최종에서 하나씩 제거), 효과 없던 개선도 보고. 최종 descriptor 버전.
### E2 Ratio test
- 이론 반복 수 N = ⌈log(1−p)/log(1−w⁴)⌉ (p = [[0.99]])와 측정값을 구분.
### E3 Homography
### E4 RANSAC
### E5 Warping
### E6 Blending
- 지표는 대리 지표 — 확대 crop과 함께 판단.
### E7 Frame interval
- 누적 오차 정의(ASSUMPTIONS 9절)와 기준 사슬 자체의 불확실도(bootstrap)를 함께 제시.
### E8 Reference frame
### E9 Parallax (Set 2)
- 실패를 숨기지 말고, 어디서/어떻게 깨지는지 그림으로.

## 4. 결과 분석과 토의 (≈ 1.5쪽) — 과제 2.4의 다섯 질문
1. 단계별로 가장 잘 된 선택과 그 이유: [[ ]]
2. 강의의 예측과 다른 결과와 그 원인: [[ ]]
3. 강의 밖에서 필요했던 것(E1b 개선 제외): 부분마다 **증상 → 추가한 것 → 배운 곳 → 제거하면 어떻게 되는지**: [[ ]]
4. Set 2가 실패하는 이유, 위반한 호모그래피 가정: [[ ]]
5. 평면 파노라마는 만족스러운가? 휴대폰은 무엇을 다르게 하는가? 다음에 시도할 것: [[ ]]

## 5. 날짜별 실패/수정 기록 (≈ 0.5쪽)
`logs/development_log.md`에서 요약 (날짜 · 증상 · 원인 · 수정 · 확인).

## 6. AI 사용 기록 (≈ 0.5쪽)
`logs/ai_usage.md`에서: 무엇을 물었나 / 무엇을 유지·수정했고 왜 / **본인이 찾은 AI 출력 오류(최소 1개)**.

## 참고문헌
- D. G. Lowe, "Distinctive Image Features from Scale-Invariant Keypoints," IJCV 60(2):91–110, 2004.
- [[E1b에서 실제로 사용한 개선의 출처만 — src/sift_variants.py 참고, 원문으로 확인]]
- [[참고한 코드가 있다면 출처]]
