# DCCA 투영 + Concat / Gated 융합 비교

고정 ArcFace·DeepPrint 임베딩을 투영한 뒤 융합·512비트 이진화한다.
**DCCA 손실만 추가했을 때 정상 BCH 복구와 타인·한쪽 교체 공격률이 어떻게 바뀌는가**를 확인한다.
학습 실행은 사용자가 아래 명령으로 시작한다. 기존 데이터/환경/모델/실험 결과는 변경하지 않는다.

## 네 조건

| 이름 | 투영 | 융합 | DCCA 가중치 |
|---|---|---|---|
| A_concat | 학습 | Concat | 0 |
| B_concat_dcca | A와 동일 | Concat | 검증으로 선택한 양수 |
| C_gated | 학습 | Gated | 0 |
| D_gated_dcca | C와 동일 | Gated | 검증으로 선택한 양수 |

핵심 비교는 B−A와 D−C다. 각 비교에서 파라미터 수·초기값·배치 순서·학습 예산이 같다.
Concat과 Gated 사이의 파라미터 수까지 맞춘 것은 아니다. 모든 개수를 기록한다.
이 네 조건은 새로 만든 동일 구조 대조군이다. 이전 MDH-FCA(1024차원 가지)·GMU와 완전히 같은 모델이 아니다.
Projection은 가중치를 공유하지 않는 얼굴·지문 별도 네트워크다.

```text
face512   × sqrt(512) → Linear512→128 → GELU → Linear128→32 → u ─┐
                                                               ├→ fusion → FC→512 ReLU → hash512 → sign(0)
finger512 × sqrt(512) → Linear512→128 → GELU → Linear128→32 → v ─┘
                                  u와 v에만 보조 DCCA 손실 적용

Concat: [u;v] 64차원
Gated: [u;v] → Linear64→32 → GELU → Linear32→32 → sigmoid(g)
       g*u+(1-g)*v 32차원
```

최종 hash512에는 ReLU를 붙이지 않는다. 신원 분류 헤드는 학습에만 사용한다.
모델 forward는 현재 얼굴·지문 임베딩만 받는다. 등록 임베딩/비트/개인별 tau/사용자 ID/전체 시험 배치는 입력하지 않는다.
검증 시 CCA를 재추정하거나 새로운 사용자별 미세조정을 하지 않는다.

## 손실과 DCCA 의미

기존 MDH 손실을 동일하게 유지한다.

```text
o = tanh(beta * raw), beta = 1 → 2 → 5 → 10 (동일 길이 epoch 구간)
L_hash = mean CE(classifier(o), identity)
         + 0.01 * [-sum(o²)/512]
         + 0.01 * [sum_samples(mean_bits(o)²)]
L_total = L_hash + lambda * L_DCCA
```

비트 균형 항은 **표본 내부 비트 균형**이며 독립성/보안 강도 보장이 아니다.
새로운 ≤32 반경 손실, reconstruction, shared/private 분기, NND는 넣지 않는다.

DCCA는 대응하는 u/v 배치를 각각 중심화하고 공분산 Cuu/Cvv와 교차 공분산 Cuv를 계산한다.
Cuu와 Cvv의 대각에 `ridge=0.001`을 더한 뒤 Cholesky whitening을 적용한다.
`L_DCCA = -mean(top_k singular_values(Lu^-1 Cuv Lv^-T))`로 정의한다.
원 논문의 합 대신 **평균 canonical correlation**을 써서 차원 수에 따른 lambda 크기 변화를 줄인다.
float64 공분산/SVD를 사용하지만 모델 파라미터는 float32이고 기울기는 두 투영층으로 전달된다.
가중치0도 같은 상관 통계를 기록하되 기울기에는 포함하지 않는다.
CCA는 좌표별 cosine 정렬이 아니며, u_j=v_j나 같은 부호를 보장하지 않는다.
Gated는 최종 해싱 손실과 공동 학습하며, 별도 CCA 회전은 모델 추론에 추가하지 않는다.

기본 투영32차원, 배치32신원(등록+질의64행)이다. 등록/질의는 같은 사람의 반복 관측이다.
중심화 공분산의 rank는 B행일 때 B−1 이하이며, ridge가 독립 표본을 늘려주지는 않는다.
작은 배치에서512차원 DCCA를 무리하게 추정하는 구성을 기본으로 삼지 않는다.
32차원 실수 표현으로부터512비트를 생성한다는 뜻이며, 512개의 독립 비밀 비트라는 뜻이 아니다.

## 데이터·분할·BCH

`reproduce_basline/dryad`의 데이터·프로토콜·BCH 평가기를 그대로 재사용한다.

- MUCT 원본3755장/276명 캐시 중149명 + Dryad 오른손 검지(ID2)149명596장.
- Dryad 참여자6은 촬영1=3,2=4 픽셀 중복으로 기존 규칙에 따라 제외한다. 원본은 보존한다.
- 실제 사람 기준89학습/30검증/30시험, split seed2026. 얼굴·지문은 **가상 대응**이다.
- 대응 seed17/29/43은 분할 내부 연결만 변경한다. 학습 초기값 seed17/29/43.
- 등록은 각각3장 임베딩 산술평균(재정규화 없음), 질의는 겹치지 않는1장.
- 네 촬영 회전: 시험120 정상 시도,3480 타인 쌍. 실제 사람은30명이다.
- 같은 사람·동일 이미지가 분할을 넘지 않고, 등록/질의 이미지도 겹치지 않는다.
- 기존 BCH GF(2^10), 단축512, t=32를 실제 실행한다. 다른 후보를 반환한 경우와 등록 비트 완전 일치를 구분한다.
- 모든 한쪽 모달리티 교체, 모달리티 누락, 상수 추측을 기록한다.
- 저장되는 공개정보는 기존 sketch80바이트다. 개인별 tau나 새 공개 보조정보를 추가하지 않는다.
- 최종 FE/key extractor는 없으며,512비트 복구율과512비트 보안 강도는 다르다.

## 선택과 일반화 진단

기본 후보 lambda = 0.01,0.1,1.0. 각 후보와 가중치0 대조군을 모두 학습한다.
각 실행의 epoch는 기존 검증 ≤32 기준/guard로 선택하고 epoch0은 후보에서 제외한다.
guard: 검증 타인≤32≤0.1%, 타인 평균HD≥96, 가변비트≥256, 상수추측≤32≤1%.
guard를 통과한 epoch가 없으면 diagnostic/guard 실패를 표시한다.

그다음 **모든 초기값·대응의 검증 결과를 합쳐 융합별 양수 lambda 하나**를 선택한다.
우선 guard 통과 실행 수, 다음 정상≤32, 평균HD, EER, 동률이면 작은lambda를 사용한다.
전부guard 실패이면 타인 수락률/EER/HD 순으로 실패 진단용 후보를 선택한다.
모든 checkpoint와 lambda를 고정해 `selection_complete.json`을 쓴 뒤에만 TEST를 평가한다.
TEST 최고 seed/lambda를 선택하지 않는다. 양수lambda가0보다 나쁘면 그대로 실패 결과로 남는다.
한쪽 교체 공격은 평가하지만 이번 선택 guard에 새로운 교체 한계값을 추가하지 않는다.

상관 일반화 진단은 선택된 모델에서 **TRAIN 임베딩만으로 canonical 방향을 적합**한다.
이 방향을 고정한 상태로 검증/시험에서 signed Pearson correlation을 계산한다.
시험 데이터에 CCA를 새로 적합해 최댓값을 보고하지 않는다.
잘못된 얼굴·지문 대응으로 순환시킨 상관도 같이 기록한다(진단만 변경, 모델 입력/학습은 변경하지 않음).
이 값은 미니배치 학습 DCCA 점수와 다르며, 정상 복구율을 대체하지 않는다.

## 실행

```bash
cd /home/uxm2/hsh/2026_2/multimodal_biometric

# 데이터와 실행 옵션만 점검; 학습/결과 폴더 생성 없음
bash reproduce_basline/dcca_fusion/run_suite.sh --check-only --device cpu

# 작은 실행 경로 검증; 논문 결과로 사용하지 않음
bash reproduce_basline/dcca_fusion/run_suite.sh --smoke --device cpu

# 본 실험: 72회 학습 × 100epoch, 선택된 A/B/C/D 총36개 endpoint 평가
bash reproduce_basline/dcca_fusion/run_suite.sh --device cpu

# 실행 시간이 필요할 때 한 대응·초기값으로 먼저 확인(8회 학습; 일반화 결론 제한)
bash reproduce_basline/dcca_fusion/run_suite.sh --device cpu --seeds 17 --pairing-seeds 17

# 의미 있는 수치/역전파/분할/BCH 검증
bash feature_extractors/run.sh -m unittest reproduce_basline.dcca_fusion.test_experiment reproduce_basline.dryad.test_dryad -v
```

정상 작동하는 GPU에서는 `--device cuda`를 사용할 수 있다. CUDA 실패를 CPU로 몰래 바꾸거나 환경을 설치하지 않는다.
진행률·경과시간·현재 학습 ETA·남은 전체 학습 ETA, 실제 BCH 평가 단계 ETA를 출력한다.
학습 ETA에는 후속 BCH 평가 시간이 포함되지 않는다. 각 실행은 새로운 폴더를 만들며 중간 재개는 지원하지 않는다.

결과는 `reproduce_basline/results/dcca_<시각>/`, 작은 검증은 `SMOKE_dcca_<시각>/`에 저장한다.

- `summary.md`, `aggregate.csv`: A/B/C/D 평균±SD. SD는 독립 참여자 기반 신뢰구간이 아니다.
- `paired_deltas.csv`, `paired_summary.json`: 같은 seed/대응의 B−A, D−C 비교. 비율 차이는0~1 단위다.
- `comparison.csv`: 실제BCH, 오류분포, 교체 공격, 선택lambda, 시험 상관.
- `validation_candidates.json`, `selection_complete.json`: 모든 검증 후보와 선택 근거.
- `evaluation/**/correlation.json`: 고정된 TRAIN 방향의 상관과 섞인 대응 대조군.
- `history.csv`: loss별 기여, 학습 상관, 검증 HD/≤32/guard.
- `source/`, `config.json`, `verification.json`: 소스·입력·체크포인트 hash, 초기값 동일성, 실행 검증.
- `public_sketch.npz`는 sketch만 포함한다. `codes_private.npz`, 모델/진단 방향 등은 비공개 연구 결과다.
- 원본 데이터·캐시·결과·체크포인트는 Git에서 제외한다.

## Novelty 평가

현재 구성 자체의 방법론적 novelty는 **낮다**. DCCA, Concat/Gated, 해싱, BCH는 기존 접근이며
이 조합만으로 새로운 원리나 최초의 시스템이라고 주장할 근거가 없다.

1. [DCCA, ICML2013](https://proceedings.mlr.press/v28/andrew13.html): 두 변환 표현의 canonical correlation 최대화.
2. [GMU,2017](https://arxiv.org/abs/1702.01992): 입력별 좌표 게이트를 통한 융합.
3. [MDHND,2019](https://arxiv.org/abs/1902.04149): 생체 융합·해싱과 오류 정정 결합.
4. [SCM, AAAI2014](https://ojs.aaai.org/index.php/AAAI/article/view/8995): 상관 정보를 활용하는 멀티모달 해싱 계열. DCCA와 같은 목적함수라는 뜻은 아니다.
5. [DCCAE, ICML2015](https://proceedings.mlr.press/v37/wangb15.html): 상관과 재구성의 결합. 본 실험에서는 미사용.

이 구현의 우선 역할은 **새 아키텍처를 주장하기 전에 가설을 검증하는 대조 실험**이다.
고정 특징·동일 BCH에서 상관 일반화, 정상 복구, 한쪽 교체 실패를 함께 비교한 실증적 가치는 있을 수 있다.
하지만 동일 설정 선행연구를 모두 배제한 문헌조사는 아니므로 최초성은 미확정이다.
상관 증대만으로 좋아졌다고 판단하지 말고 B−A/D−C 복구 향상과 공격률을 동시에 확인한다.
MUCT가 이전 프로젝트에서 반복 사용되었고 대응은 가상이라는 한계도 유지한다.
후속 기여는 실패 원인에 대응한 독자적 제약/구조, 새 사용자·다른 데이터에서의 재현,
그리고 제거 실험으로 입증해야 한다. 새 보안 보장은 본 코드에 포함되지 않는다.
