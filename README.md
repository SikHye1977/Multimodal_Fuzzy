# Multimodal Biometric Hashing for BCH Recovery

고정된 생체 특징 추출기에서 얻은 두 모달리티의 임베딩을 융합하여 **512비트 표현**을 만들고,
**BCH(t=32)** 조건에서 등록 비트열의 복구 성능을 비교하는 연구 코드입니다.
현재 논문 작성 대상은 얼굴–지문과 장문–장정맥에서 수행한 **외부 베이스라인 4종,
동일 구조 Concat 대조군, Concat+DCCA 제안 방법**의 비교입니다.

이번 실험에서는 threshold를 학습하지 않고 **τ=0으로 고정**합니다. 학습 대상은 임베딩의
투영·융합·해싱 부분입니다. 이전 Thresholding 연구 기록은 문서 하단에 별도로 보존했습니다.
핵심 결과와 실행 경로를 간략히 확인하려면 [통합 비교 안내](reproduce_basline/COMPARISON.md)를 참고하세요.

## 1. 연구 목적과 질문

생체정보를 임베딩 공간에서 잘 구분할 수 있더라도, 반복 촬영으로 생성한 두 이진표현의
해밍거리가 오류 정정 범위를 넘으면 등록 비트열을 복구하지 못합니다. 따라서 분류 정확도나
유사도뿐 아니라 **고정된 복호 조건에서의 실제 비트열 복구율**을 평가합니다.

주요 연구 질문은 다음과 같습니다.

1. 고정된 특징 추출기에서 두 모달리티를 융합하는 방법에 따라 BCH 복구율은 어떻게 달라지는가?
2. 동일한 투영·융합·해싱 구조에서 **DCCA 보조 손실**을 추가하면 정상 입력의 복구율이 개선되는가?
3. 정상 복구율의 개선과 함께 타인 복구율, 한쪽 모달리티 교체 시 복구율은 어떻게 변하는가?

여기서 `t=32`는 방법들을 비교하기 위한 **고정 실험 조건**입니다. 이 값이 모든 데이터에 최적인
정정 범위이거나 특정 암호학적 보안 강도를 보장한다고 가정하지 않습니다.

## 2. 제안 방법: Concat+DCCA

### 2.1 입력과 신경망 구조

각 모달리티의 512차원 임베딩을 서로 다른 MLP로 32차원까지 투영하고, 두 표현을 연결한 뒤
해싱 헤드에서 512차원 실수 출력을 생성합니다. 두 MLP는 가중치를 공유하지 않습니다.

```mermaid
flowchart LR
    X1["모달리티 1 이미지"] --> F1["고정 특징 추출기<br/>512D 임베딩"]
    X2["모달리티 2 이미지"] --> F2["고정 특징 추출기<br/>512D 임베딩"]
    F1 --> P1["투영 MLP 1<br/>512 → 128 → 32"]
    F2 --> P2["투영 MLP 2<br/>512 → 128 → 32"]
    P1 --> U["u: 32D"]
    P2 --> V["v: 32D"]
    U --> C["Concat<br/>64D"]
    V --> C
    C --> H["Hashing Head<br/>64 → 512 → 512"]
    H --> B["Threshold = 0<br/>512비트"]
    B --> R["BCH 복구 평가<br/>t = 32"]
    U -.-> L["DCCA 보조 손실<br/>학습 시에만 사용"]
    V -.-> L
```

- **투영 MLP:** `Linear(512,128) → GELU → Linear(128,32)`.
- **융합:** `z = concat(u,v)`, 출력 64차원.
- **해싱 헤드:** `Linear(64,512) → ReLU → Linear(512,512)`.
- **이진화:** 최종 실수 출력 `r`에서 `b_j = 1[r_j ≥ 0]`. 마지막 선형층 뒤에는 ReLU가 없습니다.
- **입력 스케일:** 신경망은 각 입력 임베딩에 공통 상수 `sqrt(512)`를 곱한 뒤 투영합니다.
- **파라미터 수:** 추론에 사용하는 투영·융합·해싱 부분은 435,520개입니다.
  학습용 신원 분류기는 별도이며 추론에는 사용하지 않습니다.

DCCA는 두 32차원 표현의 **정준상관(canonical correlation)**을 높이도록 투영층을 학습시키는
보조 목적입니다. 각 좌표를 같은 값으로 만들거나 두 생체 모달리티 사이의 자연적인 생물학적
상관관계를 전제하는 것은 아닙니다. 추론 시에는 DCCA 통계나 CCA 방향을 다시 추정하지 않습니다.

**내부 대조군 `A_concat`과 제안 방법 `B_concat_dcca`는 추론 구조가 동일합니다.**
같은 seed의 초기 가중치와 배치 순서를 맞추고 DCCA 손실 가중치만 바꾸므로,
두 조건의 차이를 DCCA 보조 학습 효과의 주된 근거로 사용합니다.

구현: [모델과 목적함수](reproduce_basline/dcca_fusion/models.py),
[DCCA 계산](reproduce_basline/dcca_fusion/cca.py).

### 2.2 등록과 검증 흐름

| 단계 | 입력과 처리 | 출력 / 저장 정보 |
|---|---|---|
| 등록 | 모달리티별 등록 이미지들의 임베딩을 평균 → 같은 전역 모델에 입력 → τ=0 이진화 | 등록 비트열 `b_e`, 기존 BCH sketch `s_e` 생성 |
| 검증 | 현재 모달리티별 이미지 1장 → 고정 추출기 → 같은 전역 모델 → τ=0 이진화 | 질의 비트열 `b_q` 생성 |
| 복구 | `b_q`와 등록 시 생성한 `s_e`를 기존 BCH에 입력 | 복원 후보 `b_hat` 또는 실패 |
| 평가 | 복구가 끝난 뒤 `b_hat`과 `b_e`의 완전 일치 여부 비교 | 실제 등록 비트열 복구 성공 여부 |

복호 함수에는 등록 임베딩이나 등록 비트열을 전달하지 않습니다. 등록 비트열은 연구 평가의
정답 비교에만 사용합니다. 개인별 τ, 추가 학습형 복호정보, 사용자별 모델을 저장하지 않습니다.
기존 sketch의 직렬화 크기는 80바이트이며, 이는 독립 정보 노출량이나 보안 강도와 같은 뜻이 아닙니다.
이 실험은 최종 암호 키를 추출하는 전체 FE.Gen/FE.Rep 구현이 아니라 **BCH 비트열 복구 평가**입니다.

## 3. 외부 베이스라인과 내부 대조군

아래 외부 베이스라인은 각 논문의 표현 생성 방식을 공통 512비트·BCH 조건에 맞춘 구현입니다.
원논문 전체 인증 시스템이나 원논문에 보고된 성능을 그대로 재현했다고 주장하지 않습니다.

| 구분 | 모델 | 투영과 융합 방식 | 융합 이후 처리 |
|---|---|---|---|
| 외부 | MDH-FCA | 각각 `512→1024, ReLU` → 연결 2048D | `2048→512, ReLU→512` → 이진화 |
| 외부 | MDH-BLA | 각각 `512→64, ReLU` → 외적 `64×64` → 펼침 4096D | `4096→512, ReLU→512` → 이진화 |
| 외부 | GMU+MDH | 각각 `512→64, tanh`; 원 입력 연결 1024D에서 sigmoid gate 64D 생성 → 좌표별 가중합 | `64→512, ReLU→512` → 이진화 |
| 외부 | PCA-ITQ | 원 입력 연결 1024D → TRAIN 중심화·PCA 512D → 학습 직교 회전 | 0을 기준으로 이진화 |
| 내부 | Concat, DCCA 제외 | 각각 `512→128, GELU→32` → 연결 64D | `64→512, ReLU→512` → 이진화 |
| 제안 | Concat+DCCA | 내부 Concat과 동일; 두 32D 투영에 DCCA 손실 추가 | 내부 대조군과 동일 |

- **MDH-FCA:** 두 정보를 연결하고 뒤의 신경망이 활용 방법을 학습합니다.
- **MDH-BLA:** `Z_ij = u_i v_j`로 두 특징의 모든 좌표 조합을 곱합니다.
- **GMU+MDH:** `z = g⊙u + (1−g)⊙v`. 학습 후에도 현재 입력마다 게이트가 달라집니다.
- **PCA-ITQ:** 학습 데이터에서 이진 양자화 오차를 줄이는 회전을 적합하며 신원 분류 정답은 사용하지 않습니다.

MDH-FCA/BLA에서는 원래 MDHND의 neural network decoder를 사용하지 않고 기존 BCH로 통일했습니다.
GMU에는 MDH 해싱 헤드와 손실을 결합했습니다. 내부 Concat은 MDH-FCA와 투영층 크기도 다르므로,
**외부 MDH-FCA와 제안 방법의 차이를 DCCA 손실 하나의 효과로 해석하지 않습니다.**

외부 신경망의 추론 파라미터 수는 MDH-FCA 2,362,368개, MDH-BLA 2,425,984개,
GMU+MDH 427,200개입니다. 모델 크기를 모두 같게 맞춘 비교는 아닙니다.
PCA-ITQ도 평균·PCA·회전 계수를 학습·저장하지만 신경망 파라미터 수와 별도로 구분합니다.

구현 및 출처: [베이스라인 모델](reproduce_basline/models.py),
[원논문 대비 변경사항](reproduce_basline/SOURCES.json), [DCCA 관련 출처](reproduce_basline/dcca_fusion/SOURCES.json).

## 4. 데이터셋과 평가 프로토콜

| 항목 | 얼굴–지문 | 장문–장정맥 |
|---|---|---|
| 데이터 | MUCT 얼굴 + Dryad 2D 지문 | `multimodal pp and pv.zip`의 대응 장문·장정맥 ROI |
| 실험 대상 | 각 데이터셋 149명씩을 연결한 가상 사용자 149개 | 실제 98명, 양손 196개 |
| 대응 관계 | 분할 안에서 생성한 가상 얼굴–지문 대응 | 파일명의 사람·손·촬영 번호로 대응 |
| TRAIN / VAL / TEST | 각 모달리티 실제 사람 기준 89 / 30 / 30명 | 실제 사람 기준 58 / 20 / 20명 |
| 특징 추출기 | ArcFace-IResNet50 / DeepPrint(flx) | CompNet / LaKNet(StarLKNet-small) |
| 등록 입력 | 모달리티별 3장 임베딩 평균 | 모달리티별 5장 임베딩 평균 |
| 평균 후 정규화 | 추가 정규화 없음 | L2 재정규화 |
| 질의 입력 | 모달리티별 1장 | 모달리티별 1장 |
| 반복 조건 | 가상 대응 3개 × 학습 seed 3개 = 9회 | 같은 분할에서 학습 seed 3개 = 3회 |
| TEST 정상 비교 | 실행당 120쌍: 30명 × 촬영 회전 4개 | 실행당 199쌍: 등록 손 40개에 대한 나머지 질의 |
| TEST 다른 사람 비교 | 실행당 3,480쌍 | 실행당 7,562쌍; 같은 사람 반대 손 199쌍은 별도 |

얼굴의 원본 캐시는 MUCT 276명·3,755장 전체이며 이 프로토콜에서는 149명만 배정합니다.
Dryad는 150명의 오른손 검지(ID 2)를 먼저 준비하고, 4장 중 독립 픽셀이 2장뿐인 참여자 6을
중복 검사로 제외하여 149명·596장을 사용합니다. **이번 비교표의 지문은 이전 U.are.U 데이터가 아닙니다.**

장문–장정맥은 원래 1,960쌍에서 어느 한 모달리티라도 정확한 픽셀 중복인 경우를 제거하여
1,954쌍을 사용합니다. 같은 사람의 모든 손과 촬영은 같은 분할에 둡니다. 손을 인식 단위로
사용하지만 양손을 서로 독립적인 두 사람으로 세지 않습니다. 파일명 대응만으로 동시 촬영이나
서로 다른 촬영 날짜·세션을 단정하지 않습니다.

LaKNet은 TRAIN 58명의 장정맥으로 먼저 학습하고 VAL로 선택한 가중치를 고정했습니다.
해당 선택은 epoch 70이며, 이후 융합 실험에서는 추출기를 추가 학습하지 않았습니다.
CompNet은 외부 Tongji 사전학습 가중치를 사용하며 사전학습 인물과 현재 데이터 사이의 중복은
독립적으로 확인하지 못했습니다.

등록과 질의 이미지가 같은 평가 시도에서 겹치지 않도록 구성합니다. 원본·반전·증강 계열은
분할을 넘지 않아야 하며, PCA·ITQ 적합에는 TRAIN만 사용합니다. 사용자 ID는 분할·학습 정답·평가에
사용할 뿐 신경망 입력이 아닙니다. 얼굴–지문을 실제 동일인의 두 생체정보로 표현하지 않습니다.

## 5. 학습 목적과 모델 선택

### 5.1 공통 해싱 손실

신경망의 512차원 실수 출력을 `r`, 학습용 연속 표현을 `o=tanh(βr)`라고 둡니다.
배치 행 수를 N, 비트 수를 D=512라 하면 구현의 목적함수는 다음과 같습니다.

$$
\begin{aligned}
L_{\mathrm{cls}} &= \frac{1}{N}\sum_{i=1}^{N}\mathrm{CE}(W_c o_i+c, y_i),\\
L_{\mathrm{quant}} &= -\frac{1}{D}\sum_{i=1}^{N}\sum_{j=1}^{D}o_{ij}^{2},\\
L_{\mathrm{balance}} &= \sum_{i=1}^{N}\left(\frac{1}{D}\sum_{j=1}^{D}o_{ij}\right)^2,\\
L_{\mathrm{hash}} &= L_{\mathrm{cls}}+0.01L_{\mathrm{quant}}+0.01L_{\mathrm{balance}}.
\end{aligned}
$$

분류 항은 신원 구분, 양자화 항은 ±1에 가까운 출력, 균형 항은 **각 표본 내부**의 비트 균형을
유도합니다. 양자화·균형 항은 구현대로 배치에 대해 합산합니다. 비트별 독립성이나 높은 엔트로피를
보장하는 손실은 아닙니다. 분류기는 학습 중에만 사용합니다.

### 5.2 DCCA 보조 손실

대응하는 투영 배치 `u`, `v`의 공분산과 교차 공분산을 구하고, 정규화된 교차 공분산의
32개 특이값(정준상관) 평균에 음수를 취합니다.

$$
T=(C_{uu}+\epsilon I)^{-1/2}C_{uv}(C_{vv}+\epsilon I)^{-1/2},\qquad
L_{\mathrm{DCCA}}=-\frac{1}{32}\sum_{k=1}^{32}\sigma_k(T)
$$

$$
L_{\mathrm{total}}=L_{\mathrm{hash}}+\lambda L_{\mathrm{DCCA}}.
$$

구현은 위와 동일한 정준 특이값을 주는 Cholesky whitening을 사용하고, 공분산·SVD를 float64로
계산합니다. `ε=0.001`, 내부 대조군은 `λ=0`입니다. 양수 후보 `λ∈{0.01,0.1,1.0}` 중 VAL로
선택하며, 보고된 두 데이터 조합의 Concat+DCCA는 모두 `λ=1.0`이 선택됐습니다.

**손실함수가 직접 해밍거리 ≤32를 강제하지는 않습니다.** `t=32`는 VAL 모델 선택 및 실제 BCH
평가에 반영합니다. 학습에서 사용하는 연속 `tanh`와 평가에서 사용하는 hard bit를 구분합니다.

### 5.3 공통 설정과 선택 절차

| 설정 | 값 |
|---|---|
| 신경망 학습 | 100 epochs, Adam, learning rate 0.001 |
| 정규화 | weight decay 1e-5, gradient norm clipping 5 |
| 배치 | 32개 신원/손; 각 등록 평균과 질의를 함께 사용, epoch당 4 rounds |
| 연속 이진화 | β=1→2→5→10, 학습 기간을 4구간으로 분할 |
| 학습 seed | 17, 29, 43 |
| PCA-ITQ | TRAIN 중심화·PCA 512D, 회전 초기화별 50회 반복 |
| 출력 / 복호 | 512비트, τ=0, 기존 BCH(t=32) |

모델은 VAL에서 타인 ≤32 비율 ≤0.1%, 타인 평균 HD ≥96, 가변 비트 ≥256,
상수 코드 추측 ≤32 비율 ≤1%라는 진단 기준을 우선 적용하고, 정상 신원/손별 평균 ≤32 비율,
평균 HD, EER 순으로 선택합니다. 통과하지 못한 실행도 숨기지 않고 진단 결과로 남깁니다.
epoch 0은 초기 상태 진단에만 사용하고 선택 후보에서 제외합니다.

얼굴–지문 외부 신경망 표는 VAL의 `best_recovery` checkpoint를 사용합니다. ITQ는 미리 정한
최종 반복을 사용합니다. DCCA 가중치도 VAL 실행들을 모아 선택한 후 checkpoint와 함께 잠그고
TEST를 평가합니다. **개별 실행의 모델 선택에는 TEST를 사용하지 않지만**, 프로젝트 전체에서는
같은 시험 인물을 여러 실험에 반복 사용했으므로 완전히 새로운 외부 검증이라고 해석하지 않습니다.

## 6. 평가 지표와 결과

### 6.1 지표 정의

- **정상 평균 비트 오류:** 같은 등록 대상의 `b_e`, `b_q` 사이 해밍거리 평균. 장문 계열은 같은 손 기준입니다.
- **≤32 달성률:** 정상 비교에서 `HD(b_e,b_q)≤32`인 비율입니다.
- **실제 BCH 복구율:** 질의 비트와 sketch로 복호한 결과가 등록 비트열과 완전히 일치한 비율입니다.
  복호기가 후보를 반환했다는 사실만으로 성공 처리하지 않습니다.
- **타인 BCH 복구율:** 타인 질의가 등록 대상의 비트열로 정확히 복구된 비율입니다.
- **한쪽 모달리티 교체 복구율:** 한 모달리티는 본인 것을 유지하고 다른 모달리티만 타인 것으로 바꾼 진단입니다.

≤32 달성률과 실제 BCH 복구율은 별도 계산합니다. 아래 비교표는 **실제 BCH 복구율**이며,
평균±표준편차로 표기합니다. 표준편차 단위는 %p입니다.

### 6.2 외부 베이스라인·내부 대조군·제안 방법

| 구분 | 모델 | 얼굴–지문 | 장문–장정맥 |
|---|---|---:|---:|
| 외부 베이스라인 | MDH-FCA | **86.76% ± 3.61%p** | 78.39% ± 13.15%p |
| 외부 베이스라인 | MDH-BLA | 49.54% ± 9.72%p | 83.42% ± 5.38%p |
| 외부 베이스라인 | GMU+MDH | 49.54% ± 5.43%p | 66.67% ± 4.79%p |
| 외부 베이스라인 | PCA-ITQ | 0.28% ± 0.39%p | 7.37% ± 1.25%p |
| 내부 대조군 | 제안 구조에서 DCCA 제외 | 75.28% ± 3.54%p | 79.40% ± 2.17%p |
| 제안 방법 | Concat+DCCA | 84.35% ± 2.57%p | **85.59% ± 3.81%p** |

굵은 수치는 각 열의 최고 평균입니다. 얼굴–지문은 9개 대응/학습 조합, 장문–장정맥은
3개 학습 seed의 평균입니다. 이 반복들은 같은 사람 분할을 재사용하므로 독립된 새 사람
표본이 아니며, 표준편차를 모집단 일반화 신뢰구간으로 해석하지 않습니다.

| 동일 구조에서 DCCA 추가 효과 | 얼굴–지문 | 장문–장정맥 |
|---|---:|---:|
| 정상 평균 HD | 26.18 → 22.93비트 | 24.80 → 20.52비트 |
| 실제 BCH 복구율 변화 | **+9.07%p** | **+6.20%p** |

차이는 반올림 전 집계값에서 계산합니다. 따라서 장문–장정맥의 표시된 두 평균
`85.59−79.40=6.19`와 원 집계값의 차이를 반올림한 `6.20%p`는 끝자리에서 다를 수 있습니다.

### 6.3 복구율과 함께 확인할 타인·교체 결과

장문–장정맥에서 대표 모델들의 결과는 다음과 같습니다. 이 표에서는 낮을수록 좋습니다.

| 모델 | 다른 사람 BCH 복구율 | 타인 장문 + 본인 장정맥 | 본인 장문 + 타인 장정맥 |
|---|---:|---:|---:|
| MDH-FCA | 0.0000% | 0.50% | 0.00% |
| MDH-BLA | 0.0705% | 5.86% | 0.67% |
| 내부 Concat | 0.0044% | 2.35% | 0.00% |
| Concat+DCCA | 0.0264% | 7.20% | 0.17% |

얼굴–지문에서도 DCCA 추가 후 타인 BCH 복구율은 0.0223%→0.0447%,
타인 얼굴+본인 지문 교체 복구율은 1.53%→7.46%로 증가했습니다.
**정상 복구율 개선이 모든 공격 조건의 개선을 의미하지는 않습니다.**

얼굴–지문 교체 평가는 시험 집합 내 모든 대체 조합, 장문–장정맥은 질의별 타인 한 명을
고정 난수로 선택한 평가입니다. 두 데이터 조합의 교체 수치를 직접 비교하지 않습니다.
관측된 0%는 시험한 유한 표본에서 성공이 없었다는 뜻이며 공격 불가능의 증명이 아닙니다.

## 7. 논문에서 설명할 관찰 결과와 해석 범위

- **확인한 효과:** 두 데이터 조합 모두에서 동일 구조 대비 DCCA 추가 후 정상 BCH 복구율이 높아졌습니다.
- **외부 방법과 비교:** 얼굴–지문에서는 MDH-FCA가 제안 방법보다 2.41%p 높습니다.
  장문–장정맥에서는 제안 방법의 평균이 가장 높지만 MDH-BLA와의 차이는 2.18%p입니다.
  그 차이의 사람 단위 bootstrap 95% 구간은 -1.01~+5.17%p여서 확실한 우위로 단정하지 않습니다.
  이 구간은 같은 세 seed의 예측을 고정한 탐색적 분석이며 다중비교 보정이나 새 분할 반복을 포함하지 않습니다.
- **비교 공정성의 범위:** 내부 A/B는 같은 구조·초기화·배치 조건입니다. 외부 방법들까지
  모델 크기나 하이퍼파라미터 탐색 예산이 동일한 것은 아닙니다. 제안 방법에는 DCCA 가중치 탐색이 있습니다.
- **작동 원리 해석:** 복구율 향상만으로 시험 인물의 모달리티 상관이 증가했다거나 자연적인
  생물학적 상관을 학습했다고 주장하지 않습니다. 상관 진단과 모달리티 교체 결과를 함께 봅니다.
- **기여의 표현:** 고정 특징·공통 BCH 조건에서 상관 보조 학습의 효과와 실패 조건을 비교한
  실증적 기여로 기술합니다. DCCA·Concat·해싱·BCH의 결합 자체가 최초라는 주장은 하지 않습니다.
- **보안과 일반화:** 512비트 표현 길이는 512비트 비밀성을 뜻하지 않습니다. 전체 FE 키 추출,
  공개 sketch 기반 최적화 공격, 미관측 인물 분할·외부 데이터 일반화는 추가 검증 대상입니다.

## 8. 실행과 재현

### 8.1 준비물

Python 3.10 이상, PyTorch·NumPy, C++17 지원 `g++`가 필요합니다. 특징 추출에는
[추출기 설명서](feature_extractors/README.md), [장문 추출기 의존성·가중치 안내](feature_extractors/PALM_SMOKE.md)를 참고합니다.
`feature_extractors/run.sh`는 저장소의 `feature_extractors/.venv/bin/python`을 사용합니다.
데이터셋·사전학습 가중치·환경은 별도로 준비하며 실행 코드가 자동 설치하지 않습니다.

아래 명령은 저장소 루트에서 실행합니다. 코드가 가진 과거 실행 폴더 기본값은 로컬 기록이므로
새 환경에서는 실제 생성된 폴더를 옵션으로 지정해야 합니다. `--check-only`는 입력·조건 확인,
`--smoke`는 짧은 동작 검사이며 본 결과를 재현하는 성능 실행과 구분합니다.

### 8.2 얼굴–지문

MUCT 얼굴 캐시와 Dryad 지문 캐시를 [Dryad 준비 절차](reproduce_basline/dryad/README.md)에 따라 준비합니다.
본 비교는 이전 U.are.U 기반 `reproduce_basline.run`이 아니라 아래 두 실행을 사용합니다.

```bash
# 외부 베이스라인: 표 이외의 단일 모달리티·고정 변환 진단도 기본 suite에 포함
bash reproduce_basline/dryad/run_suite.sh --device cpu

# 내부 Concat / Concat+DCCA 및 Gated 대조 실험
bash reproduce_basline/dcca_fusion/run_suite.sh --device cpu
```

두 실행 모두 `--face-cache /path/to/face_embeddings.npz`와
`--finger-cache /path/to/fingerprint_embeddings.npz`를 지원합니다. 지문 캐시 폴더에는
중복 감사 결과 등 준비 단계의 메타데이터도 함께 있어야 합니다.

### 8.3 장문–장정맥

먼저 [LaKNet 학습과 임베딩 캐시 생성](scripts/palm_tau0/README.md)을 완료하고,
고정된 캐시로 내부/제안 실험을 실행한 다음 외부 베이스라인을 같은 조건에 연결합니다.

```bash
# 1. TRAIN 사람들로 LaKNet 학습, VAL 선택 후 두 모달리티의 캐시 생성
bash feature_extractors/run.sh -m scripts.palm_tau0.run \
  --archive '/path/to/multimodal pp and pv.zip' --device cuda

# 2. 내부 대조군과 제안 방법 학습·평가
bash feature_extractors/run.sh -m reproduce_basline.palm_dcca.run \
  --source-run /path/to/completed_palm_tau0_run

# 3. 외부 베이스라인 학습·평가 및 2번 결과와 통합
bash feature_extractors/run.sh -m reproduce_basline.palm_baselines.run \
  --reference-run /path/to/completed_palm_dcca_run
```

LaKNet 추출기 학습에는 `--device cpu`도 지원하지만 GPU보다 느립니다.
이후 임베딩 기반 장문 융합/베이스라인 실행은 CPU 4 threads를 기본으로 사용합니다.
외부 베이스라인 실행은 완료된 2번 실행의 등록 계획·가중치·평가 결과·소스 해시를 검증합니다.
`palm_unimodal/`, `palm_dcca_controls/`의 공통 모듈을 재사용하지만 해당 추가 실험을 먼저 실행할 필요는 없습니다.

### 8.4 코드 검사

다음 합성 입력 검사는 데이터셋이나 과거 결과 없이 실행할 수 있습니다.

```bash
bash feature_extractors/run.sh -m unittest \
  reproduce_basline.test_baselines \
  reproduce_basline.dryad.test_dryad \
  reproduce_basline.dcca_fusion.test_experiment \
  scripts.palm_tau0.test_protocol
```

기존 완료 캐시·참조 실행이 준비된 로컬 환경에서는 아래 통합 검사도 실행합니다.
이 검사들의 기본 경로는 최초 보고에 사용한 실행 폴더를 가리킵니다.

```bash
bash feature_extractors/run.sh -m unittest \
  reproduce_basline.palm_dcca.test_protocol \
  reproduce_basline.palm_unimodal.test_experiment \
  reproduce_basline.palm_dcca_controls.test_experiment \
  reproduce_basline.palm_baselines.test_experiment
```

커밋 `55419b3` 작성 시 로컬 51개 검사 및 데이터 없는 소스 복사본의 합성 검사 29개가 통과했습니다.

## 9. 코드 위치와 결과 추적

| 경로 | 역할 |
|---|---|
| [reproduce_basline/models.py](reproduce_basline/models.py) | 외부 베이스라인 모델·공통 MDH 손실·PCA/ITQ |
| [reproduce_basline/bch.py](reproduce_basline/bch.py) | 등록 sketch 생성과 질의 비트 복구를 분리한 BCH 연결 |
| [reproduce_basline/dryad/](reproduce_basline/dryad/README.md) | MUCT–Dryad 데이터 구성·외부 비교 |
| [reproduce_basline/dcca_fusion/](reproduce_basline/dcca_fusion/README.md) | 제안 모델·DCCA·얼굴–지문 내부 대조 실험 |
| [reproduce_basline/palm_dcca/](reproduce_basline/palm_dcca/README.md) | 장문–장정맥 내부/제안 실험 |
| [reproduce_basline/palm_baselines/](reproduce_basline/palm_baselines/README.md) | 장문–장정맥 외부 비교·통합 보고 |
| [scripts/palm_tau0/](scripts/palm_tau0/README.md) | LaKNet 학습·고정 특징 캐시 준비 |
| [reproduce_basline/COMPARISON.md](reproduce_basline/COMPARISON.md) | 비교표와 실행 순서 요약 |

현재 표의 원 집계는 다음 로컬 실행을 기준으로 합니다. 이 결과 폴더들은 Git에 포함하지 않습니다.

| 실험 | `reproduce_basline/results/` 아래 실행 폴더 | 주 집계 파일 |
|---|---|---|
| 얼굴–지문 외부 | `dryad_20261130_110210_512337` | `aggregate.csv`, `summary.md` |
| 얼굴–지문 내부/제안 | `dcca_20261130_143805_140902` | `aggregate.csv`, `paired_deltas.csv`, `summary.md` |
| 장문–장정맥 내부/제안 | `palm_dcca_20261130_172042_663419` | `comparison.json`, `aggregate.json` |
| 장문–장정맥 외부 통합 | `palm_baselines_20261201_093518_163414` | `comparison.csv`, `aggregate.json`, `paired_changes.json`, `REPORT.md` |

각 실행의 `config.json`, 코드 사본 `source/`, 선택 기록 `selection_complete.json`을 함께 보존합니다.
이미지·임베딩·개인별 비트열·가중치·실행별 원시 결과는 제외하고, 논문용 집계 수치와 설명만 문서에 기재합니다.
문서상의 백분율은 반올림값이므로 후속 통계 계산에는 원 집계 파일을 사용합니다.

## 이전 Thresholding 실험 기록

<details>
<summary>S5~S44 및 C1 등 이전 연구의 설명과 실행 방법 펼치기</summary>

다음은 현재 융합·해싱 비교 이전의 실험 기록입니다. 데이터셋, 등록 방식과 threshold 생성 방식이
현재 실험과 다르며, 일부는 로컬에만 남아 있는 미커밋 실험입니다. 위 논문용 비교표와 혼합하지 않습니다.

고정된 얼굴·지문 512차원 임베딩을 비트열로 변환하는 Thresholding 연구 코드입니다.
실험 비교 보고서의 S5~S9 및 후속 V5 실험과 그 실행에 필요한 공통 코드, 테스트,
특징 추출 소스를 선별했습니다.

| 실험 | 비교 내용 | 실행 스크립트 |
|---|---|---|
| S5 | 모달리티별 512차원 tau: zero / fixed / dynamic | `scripts/s05_threshold512/train.py` |
| S6 | soft bit / STE / BCH 정정 범위 손실 A·B·C | `scripts/s06_bch_loss_abc/train.py` |
| S7 | C 손실 고정, fixed / dynamic tau 비교 | `scripts/s07_fixed_dynamic/train.py` |
| S8 | V3 공통·모달리티별 scalar·512차원 tau | `scripts/s08_threshold_v3/train.py` |
| S9 | 등록 1장 기준선 / 등록 5장 평균 / 집합 통계 tau 학습, 질의 1장 | `scripts/s09_multisample/train.py` |
| S11 | V5 등록/질의 학습·타인 제약·차원별 공유 MLP A/B/C/D | `scripts/s11_threshold_v5/train.py` |
| S12 | V5-D 공유 MLP 폭 32/64/128 비교 + tau 단독 추정 진단 | `scripts/s12_v5_capacity/train.py` |
| S13 | V6 MLP128 유지 + 32비트 tau 코드 + 추정 억제 A/B/C | `scripts/s13_threshold_v6/train.py` |
| S22 | A/B/C 고정 소규모 TRAIN 과적합·새 질의·새 사람 진단 | `scripts/s22_fixed_overfit/train.py` |
| S23 | 질의 1/2장·TRAIN 잔차 증강·검증 기반 선택 비교 | `scripts/s23_query_generalization/train.py` |
| S27 | S19-D 유지 + 복구 범위 손실 + 공개 τ 추정 억제 + 저장 비트 제한 | `scripts/s27_tau_privacy/train.py` |
| S28 | 공개 τ 공격 강화·시작 시점·투영·양자화 원인 분리 | `scripts/s28_privacy_ablation/train.py` |
| S29 | C1 조건부 분위수 분포와 공통 단조 오차 모델 학습 | `scripts/s29_learned_quantile/train.py` |
| S30 | 기존 S19-D τ 고정 + 좌표별 2·4·8비트 분위수 양자화 | `scripts/s30_tau_quantiles/run.py` |

[S30 저장 형식 비교·실행](scripts/s30_tau_quantiles/README.md).

[S28 실행·비교 조건](scripts/s28_privacy_ablation/README.md),
[S29 구조·실행·novelty 범위](scripts/s29_learned_quantile/README.md).

[S27 실행 및 해석](scripts/s27_tau_privacy/README.md): 기존 S19-D 대조군과 A/B/C를
비교합니다. C의 저장 예산 32/64/128/256비트를 포함해 기본 21회 학습하며,
BCH 보조정보만 본 공격자와 τ·저장 코드도 본 공격자의 추정 이득을 별도로 평가합니다.

[S22 실행 및 해석](scripts/s22_fixed_overfit/README.md): 기존 A/B/C를 1/8/32개 신원의 고정 등록·질의로 반복 학습하고, 같은 신원의 새 촬영과 새 사람을 별도로 평가합니다. 기본 9회이며 실제 데이터 학습은 실행 명령을 입력하면 시작합니다.

[S23 실행 및 해석](scripts/s23_query_generalization/README.md): C 모델 규모와 등록 기준을 유지하며 질의 다양성과 체크포인트 선택 효과를 나눠 비교합니다. 기본 9회 학습으로 4조건 × 3seed 결과를 얻고, TEST는 모든 선택 후에만 평가합니다.

V5 모델은 `Thresholding Model V5.py`이며 실행 방법과 구조는
[V5 실험 설명서](scripts/s11_threshold_v5/README.md)에 있습니다. 로컬 V4/S10 파일에
의존하지 않습니다. 기본 실행은 user_vector 4조건 × 3seed입니다.

[S12 설명서](scripts/s12_v5_capacity/README.md)는 모델 크기 비교(9회)와 기존 V5
체크포인트의 재학습 없는 진단 명령을 제공합니다. S12는 S11의 모델·손실·프로토콜·
평가·체크포인트 도구를 재사용하며, 원래 V5 파일을 변경하지 않습니다.

V6 모델은 `Tresholding_Model_V6.py`입니다. [S13 설명서](scripts/s13_threshold_v6/README.md)에
실제 코드 비트 예산, 보안 진단 범위, 실행 명령을 정리했습니다. S13도 S11/S12의 공통
프로토콜·손실·진단을 재사용합니다. 보조 추정기는 학습·평가에만 사용하며 배포 모델에
포함되지 않습니다. 실제 데이터 학습은 사용자가 명령을 실행할 때 시작합니다.

## 포함 범위

`PUBLICATION_FILES.txt`가 커밋 대상으로 선정한 파일 목록입니다. 루트 `.gitignore`는
이 목록의 파일만 허용하므로 새 코드를 추가할 때 두 파일도 함께 갱신해야 합니다.

- 모델: `Thresholding_Model_512.py`, `Thresholding Model V3.py`, `Thresholding_Model_Set.py`.
- `scripts/common/`에 데이터 처리, 손실, 평가, 실행 도구를 모았습니다. 실험 스크립트끼리
  import하지 않는 S5~S9 구조를 유지합니다. S12는 같은 V5를 확장하는 실험으로 S11의
  도구를 재사용합니다. 최초 `Thresholding Model.py`는 기준 실행을 위해 유지합니다.
- `scripts/common/bch_evaluator.py`는 BCH 평가를 독립적으로 제공합니다. Fusion 모델과
  `scripts/train_fusion.py`는 포함하거나 import하지 않습니다.
- `scripts/common/bch_bridge.cpp`는 기존 C ABI를 유지한 C++ 연결 코드입니다.
  Fusion 신경망 의존성은 없습니다. BCH 후보와 등록 비트열의 완전 일치를 검사합니다.
- 얼굴·지문 특징 추출 코드는 포함하고, 외부 코드의 출처와 라이선스를 함께 보관합니다.

데이터셋, 가중치, 체크포인트, 임베딩, 개별 비트열, 실험 결과, 보고서의 원본 이미지와
가상환경은 포함하지 않습니다. ArcFace/DeepPrint 가중치는 각 `SOURCES.json`과
상위 배포처의 이용 조건에 따라 별도로 준비해야 합니다. `SOURCES.json`은 원실험의
출처·파일 해시 기록이므로 이 선별 저장소에 없는 원본 파일을 설명하는 항목도 있습니다.

## 폴더와 실행 방법

각 실험 폴더에는 `train.py`와 해당 실험의 `README.md`가 있습니다.
프로젝트 루트에서 다음과 같이 실행합니다. S5~S9는 직접 `train.py` 경로로 실행하는
방식도 지원하며, S11/S12는 아래의 모듈 실행 방식을 사용합니다.

```bash
python -m scripts.s05_threshold512.train --help
python -m scripts.s06_bch_loss_abc.train --help
python -m scripts.s07_fixed_dynamic.train --help
python -m scripts.s08_threshold_v3.train --help
python -m scripts.s09_multisample.train --help
python -m scripts.s11_threshold_v5.train --help
python -m scripts.s12_v5_capacity.train --help
python -m scripts.s12_v5_capacity.diagnose --help
```

`common/data.py`는 데이터/쌍 구성, `losses.py`는 손실, `metrics.py`는 평가/선택,
`training.py`는 배치 일정과 출력 수집, `runtime.py`는 로그/저장,
`reporting.py`는 결과 집계, `provenance.py`는 실행 이력 검증을 담당합니다.
합성 테스트 입력은 `scripts/tests/helpers.py`에 있습니다.

이전 평면 구조의 실행 경로는 위 모듈 경로로 바뀌었습니다. 로컬에 남아 있는
공개 대상 밖의 과거 실험 스크립트는 이 리팩터링의 실행 지원 범위에 포함하지 않습니다.

## 환경과 데이터 준비

Python 3.10 이상, PyTorch와 NumPy를 사용합니다. 이미지에서 임베딩을 추출할 경우
`feature_extractors/requirements.txt`의 추가 의존성이 필요하며, 실제 BCH 복구 평가에는
C++17을 지원하는 `g++`가 필요합니다. 설치와 가중치 준비는 자동 실행하지 않습니다.

실험에 사용한 패키지와 실행 예시는 [특징 추출 설명서](feature_extractors/README.md)를
참고합니다. `feature_extractors/run.sh`는 `feature_extractors/.venv/bin/python`을 사용하므로
새 환경에서는 해당 가상환경을 준비하거나, 준비한 Python으로 스크립트를 직접 실행합니다.

MUCT와 U.are.U는 별도로 준비합니다. 두 데이터셋 사이에 실제 동일인 대응은 없으며,
이 코드의 얼굴·지문 대응은 가상 사용자 대응입니다. 얼굴은 사람 단위로, 지문은 한 사람의
모든 손가락을 묶어서 분할합니다. 사용자 ID는 분할·손실 라벨·평가용이며 모델 입력이 아닙니다.

전체 실행에는 다음 준비 순서가 필요합니다.

1. 데이터셋과 특징 추출기 가중치를 별도로 준비합니다.
2. `python -m feature_extractors.smoke_test --device cuda`로 임베딩과 manifest를 생성합니다.
   데이터 위치 등의 옵션은 `--help`로 확인합니다.
3. `python -m scripts.bootstrap.train`으로 최초 실험을 완료해 기준 실행 폴더를 만듭니다.
   입력 경로와 학습 설정은 이 스크립트의 `--help`를 확인합니다.
4. S5~S9에 `--source-run <완료된_기준_실험_폴더>`와
   `--embedding-dir <임베딩_폴더>`를 지정합니다.

기존 기본 경로는 원실험의 로컬 경로입니다. 공개 저장소에는 그 결과가 없으므로
새 환경에서는 위 경로를 명시해야 합니다. `prepare_source()`는 설정·완료 상태·분할·쌍 목록,
`best_threshold.pt`, `final_model.pt` 및 코드/임베딩 해시를 검사합니다.
이 검사를 유지했으므로 코드만 받은 상태에서 곧바로 학습할 수는 없습니다.
기존 초기 실행은 `common/provenance_snapshots/train_thresholding.py.txt`에 보존한 원본의
고정 SHA-256으로 확인합니다. 이 파일은 실행하거나 import하지 않습니다.
새 초기 실행은 `source_format=thresholding-bootstrap-v2`와 공통 모듈을 포함한 전체 코드 해시를
함께 기록하고 검증합니다. 기존 결과 파일이나 저장된 해시를 다시 쓰지 않습니다.
다른 데이터나 설정으로 새 기준 실행을 만들면 기존 보고서와 동일한 결과를 재현하는 것은 아닙니다.

실험별 옵션과 지표 정의:

- [S5](scripts/s05_threshold512/README.md)
- [S6](scripts/s06_bch_loss_abc/README.md)
- [S7](scripts/s07_fixed_dynamic/README.md)
- [S8](scripts/s08_threshold_v3/README.md)
- [S9](scripts/s09_multisample/README.md)

## 검증

프로젝트 루트에서 준비된 Python으로 실행합니다. 다음 테스트는 합성 입력과 임시 폴더를
사용하며 실제 생체 데이터셋을 학습하지 않습니다. BCH 테스트에는 `g++`가 필요합니다.

```bash
python -m unittest \
  scripts.tests.test_threshold512 \
  scripts.tests.test_bch_loss_abc \
  scripts.tests.test_fixed_dynamic \
  scripts.tests.test_threshold_v3 \
  scripts.tests.test_multisample \
  scripts.tests.test_layout -v
```

BCH 코드 자체의 테스트는 `make -C BCH test`로 실행할 수 있습니다.
`test_bch_loss_abc`에는 다섯 스크립트가 Fusion 모듈을 가져오지 않는지 확인하는 검사와
0~32비트 오류의 실제 복구 검사가 포함됩니다. 정정 범위 이내 비율, 실제 BCH 비트 복원율,
암호 키 복원율은 서로 다른 지표입니다. 이 저장소는 전체 FE의 키 생성·복구 보안을 검증하지 않습니다.

## C1: 4비트 분위수 보조정보 실험

등록 5장·질의 1장, 고정 등록 512비트와 BCH t=32를 유지하는 C1을 추가했습니다.
실행 방법과 보안 평가 범위는 [C1 설명서](scripts/s16_quantile_thresholding/README.md)에 있습니다.

```bash
python -m scripts.s16_quantile_thresholding.c1 --check-only --device cpu
python -m scripts.s16_quantile_thresholding.c1 --device cuda
python -m unittest scripts.s16_quantile_thresholding.test_c1 -v
```

C1 실행기는 V5/V6 및 다른 후속 실험 패키지에 의존하지 않습니다.
기존 수식과 평가를 분리한 코드이며 C1, tau=0, 누출 양성 대조군만 실행합니다.

## S17: 같은 C1 코드에서 tau 범위·학습 비교

[S17 설명서](scripts/s17_c1_refinement/README.md)는 기존 C1, tau 범위 확대,
BCE 표 학습, BCH 반경을 반영한 표 학습을 비교합니다. 등록 비트와 개인별 4비트 코드는
같게 유지하고 공통 tau 표만 바꿉니다. 공개정보 공격·실제 BCH 평가를 포함합니다.

```bash
bash feature_extractors/run.sh -m scripts.s17_c1_refinement.train --check-only --device cpu
bash feature_extractors/run.sh -m scripts.s17_c1_refinement.train --device cuda
```
데이터·임베딩·가중치·실험 결과는 포함하지 않습니다. 코드/보조정보를 공개한 상태의
공격 진단을 제공하지만 전체 시스템의 zero leakage나 특정 보안 강도를 보장하지 않습니다.

## S18: 고정 프로토콜에서 C1 학습 목표 확인

[S18 설명서](scripts/s18_c1_alignment/README.md)는 ±0.04 C1을 기준으로
전체 표 학습, 4개 공통 보정 파라미터 학습, 복구 경계 손실, 실제 복구율 직접 탐색을 비교합니다.
등록·질의·타인 샘플과 온도를 고정하고 매 epoch의 손실/실제 비트 오류/복구율을 함께 기록합니다.

```bash
bash feature_extractors/run.sh -m scripts.s18_c1_alignment.train --check-only --device cpu
bash feature_extractors/run.sh -m scripts.s18_c1_alignment.train --device cuda
```

## S19-D: 등록 집합 인코더와 복구 경계 손실

[S19 설명서](scripts/s19_neural_threshold/README.md)에 등록 5장 기반 512차원 τ,
10 epoch warm-up과 복구 경계·성공 유지 손실, 공개 τ 공격 및 BCH 평가를 정리했습니다.
`--arms D`는 D만 실행합니다. 원실험의 A/B/C/D 공통 구현은 호환성을 위해 유지합니다.
S11의 모델·학습 도구와 S12의 진단·출력 경로 도구를 필수 의존 파일로 포함하며,
이미 공개된 S16 공격 평가 코드를 재사용합니다. Fusion은 필요하지 않습니다.

```bash
bash feature_extractors/run.sh -m scripts.s19_neural_threshold.train --arms D --check-only --device cpu
bash feature_extractors/run.sh -u -m scripts.s19_neural_threshold.train --arms D --device cuda --seeds 17 29 43
bash feature_extractors/run.sh -m unittest scripts.s19_neural_threshold.test_experiment -v
```

새 환경에서는 위 데이터 준비 절차를 완료하고 `--source-run`과 `--embedding-dir`을
지정합니다. 데이터·가중치·체크포인트·결과는 포함하지 않습니다.
기존 D/last(epoch 100)는 공개 τ 공격에서 얼굴·지문 BCH 등록 비트 복원이 모두 100%였으므로,
높은 정상 복구율이 공개정보 보호까지 만족한 결과는 아닙니다. 보안 제약으로 선택한
best는 세 seed 모두 epoch 0이었으며, 코드에서도 best/last를 별도로 평가합니다.

## S20: Reliability 기반 비트 보정과 BCH

[S20 설명서](scripts/s20_reliability_correction/README.md)는 τ를 고정하고 질의 비트별
일치 확률을 학습합니다. 보정 없음, 거리 기반 후보 탐색, 학습 신뢰도의 직접 보정,
학습 신뢰도의 후보 탐색을 실제 BCH와 타인 수락률로 비교합니다.
기본 τ=0이며 `--threshold-checkpoint`로 기존 V5/S19 등록 모델을 동결해 사용할 수 있습니다.

```bash
bash feature_extractors/run.sh -m scripts.s20_reliability_correction.train --check-only --device cpu
bash feature_extractors/run.sh -m scripts.s20_reliability_correction.train --device cuda
```

## S21: Reliability 보정 A/B/C 비교

[S21 설명서](scripts/s21_reliability_abc/README.md)는 A(반전 기준 선택),
B(BCH 반경 손실과 실제 복구율 기반 모델 선택), C(기존 공개 syndrome 입력 추가)를 비교합니다.
τ=0, 등록 5장·질의 1장, 등록 비트와 기존 BCH를 유지하고 모든 모델·정책을 VAL에서 확정한 뒤
TEST를 평가합니다. 학습 진행과 남은 시간을 출력하며 기본 설정은 3조건 × 3 seed입니다.

```bash
bash feature_extractors/run.sh -m scripts.s21_reliability_abc.train --check-only --device cpu
bash feature_extractors/run.sh -m scripts.s21_reliability_abc.train --device cuda
bash feature_extractors/run.sh -m unittest scripts.s21_reliability_abc.test_experiment -v
```

## S24: 오류 비트 식별 손실과 검증 악화 방지

[S24 설명서](scripts/s24_error_selection/README.md)는 S23의 두 실제 TRAIN 질의를 유지하고,
기존 C 모델에서 순위 손실과 오반전 비용 손실을 비교합니다. 같은 학습 이력에서 기존 선택과
검증 집합별 오류 증가·기존 성공 손실을 막는 선택을 비교하는 대조군도 포함합니다.
기본 9회 학습으로 12개 조건별 결과를 만들며, 진행 상황과 ETA를 출력합니다.

```bash
bash feature_extractors/run.sh -m scripts.s24_error_selection.train --check-only
bash feature_extractors/run.sh -m scripts.s24_error_selection.train --device cuda
```

## S25: S19-D Thresholding과 Fusion Encoder–Decoder 연결

[S25 설명서](scripts/s25_threshold_fusion/README.md)는 S19-D의 등록 5장 기반 512차원 τ와
공동 복호코드 128비트, Self/Cross-Attention Decoder를 연결합니다. Threshold 고정과
공동 미세조정을 같은 조건에서 비교하고, τ 단독 기준선·입력 제거·기존 BCH t=32를 평가합니다.
기본 출발점은 공개 τ 누출이 확인된 마지막 모델이므로 복구 성능 탐색용입니다.
τ를 포함한 실제 payload는 32,896비트이며, 학습 진행률과 ETA를 표시합니다.

```bash
bash feature_extractors/run.sh -m scripts.s25_threshold_fusion.train --check-only --device cpu
bash feature_extractors/run.sh -u -m scripts.s25_threshold_fusion.train --device cuda
```

## S31: 입력 부호 제한과 공개 코드 조건부분포 정렬

[S31 설명서](scripts/s31_tau_distribution/README.md)는 같은 4비트 학습형 Thresholding 모델에서
기준 R, 입력 부호 제한 A, 조건부분포 JS 정렬 B, 두 방법을 결합한 C를 비교합니다.
네 조건 모두 첫 epoch부터 양자화·공개정보 공격 억제를 적용하고 BCE warm-up은 사용하지 않습니다.
기존 28,004개 파라미터, 등록 5장·질의 1장, 고정 등록 비트, BCH t=32를 유지합니다.
진행률·ETA, 복구·공격 지표, 실제 저장 payload와 분포 정렬의 평가 가능 좌표 수를 기록합니다.

```bash
bash feature_extractors/run.sh -m scripts.s31_tau_distribution.train --check-only --device cpu
bash feature_extractors/run.sh -u -m scripts.s31_tau_distribution.train --device cuda --seeds 17 29 43
bash feature_extractors/run.sh -m unittest scripts.s31_tau_distribution.test_experiment -v
```

## S32: 분포 정렬 강도와 학습 기울기 비교

[S32 설명서](scripts/s32_tau_tradeoff/README.md)는 입력 부호를 유지한 4비트 Thresholding에서
JS 가중치 0.03/0.1/1.0과 hard/soft histogram 학습을 비교합니다. 기준 모델을 포함해
7조건 × 3 seed이며 복구·공격 평가와 함께 상수 τ 수렴, 손실별 기울기를 기록합니다.
실제 이진화와 공개정보 감사는 모든 조건에서 저장된 hard 코드를 사용합니다.

```bash
bash feature_extractors/run.sh -m scripts.s32_tau_tradeoff.train --check-only --device cpu
bash feature_extractors/run.sh -u -m scripts.s32_tau_tradeoff.train --device cuda --seeds 17 29 43
bash feature_extractors/run.sh -m unittest scripts.s32_tau_tradeoff.test_experiment -v
```

## S33: 모달리티별 정렬과 실제 코드 공격 억제

[S33 설명서](scripts/s33_code_guard/README.md)는 Soft 정렬에서 지문 가중치를 완화하는 M,
실제 저장 코드의 공격 복구 범위를 억제하는 G, 두 변경을 결합한 MG를 기준 R과 비교합니다.
TRAIN 공격 표는 해당 사람의 모든 등록/손가락을 제외하고 피팅합니다. 기존 best와
추가 코드 공격 검증을 적용한 guarded_best를 함께 기록해 학습·선택 효과를 구분합니다.
기본 4조건 × 3 seed이며 진행률과 ETA, 실제 BCH 및 독립 공격 평가를 포함합니다.

```bash
bash feature_extractors/run.sh -m scripts.s33_code_guard.train --check-only --device cpu
bash feature_extractors/run.sh -u -m scripts.s33_code_guard.train --device cuda --seeds 17 29 43
bash feature_extractors/run.sh -m unittest scripts.s33_code_guard.test_experiment -v
```

## S34: 공동 입력을 사용하는 학습형 Threshold

[S34 설명서](scripts/s34_multimodal_threshold/README.md)는 G의 손실·저장 조건을 유지하고
독립 예측 A, 공동 MLP B, 반영 정도를 학습하는 공동 조정 C를 비교합니다.
C와 파라미터 수가 같은 독립 대조군 A_capacity를 포함해 기본 4조건 × 3 seed입니다.
가상 사용자별 τ를 따로 저장하고 실제 사람/손가락 구분을 유지합니다. 공동 복구 상태,
상대 모달리티 교체·제거 진단, 독립 공개정보 공격 평가와 진행률·ETA를 기록합니다.

```bash
bash feature_extractors/run.sh -m scripts.s34_multimodal_threshold.train --check-only --device cpu
bash feature_extractors/run.sh -u -m scripts.s34_multimodal_threshold.train --device cuda --seeds 17 29 43
bash feature_extractors/run.sh -m unittest scripts.s34_multimodal_threshold.test_experiment -v
```


## S35: 타인 거리 보존과 고정된 A 위의 공동 조정

[S35 설명서](scripts/s35_aligned_residual/README.md)는 S34 A/best를 공통 출발점으로
기존 손실 추가학습, 타인 거리 보존 손실 추가, 고정 A 위의 독립/공동 조정 경로를 비교합니다.
I/J는 동일한 6,084개 조정 파라미터만 학습합니다. 기본 suite는 원래 가상 대응과
두 재배정에서 4조건 × 3 seed를 반복하며, 총 36회 추가학습입니다.
실제 BCH·공개정보 공격·공동 입력 진단·대응별 집계·진행률/ETA를 포함합니다.

```bash
bash feature_extractors/run.sh -m scripts.s35_aligned_residual.run_suite --check-only --device cpu
bash feature_extractors/run.sh -u -m scripts.s35_aligned_residual.run_suite --device cuda --seeds 17 29 43 --pairings original 29 43
bash feature_extractors/run.sh -m unittest scripts.s35_aligned_residual.test_experiment -v
```


## S36: 후보 τ 오류 예측과 공동 선택

[S36 설명서](scripts/s36_candidate_threshold/README.md)는 등록 5장으로 후보 τ별 질의
비트 오류를 예측하고 공통/별도 512차원 τ를 선택하는 A–E를 비교합니다. 기본 15회
(5조건 × 3 seed)이며, 양쪽 모두 32비트 이하인 비율을 우선 평가합니다. 기존 BCH·공개정보
공격 평가, 위험 예측 검증, 가상 대응 교체 진단, 진행률·ETA를 포함합니다. 공통 τ는
실제 저장할 때 한 번만 저장합니다.

```bash
bash feature_extractors/run.sh -m scripts.s36_candidate_threshold.train --check-only --device cpu
bash feature_extractors/run.sh -u -m scripts.s36_candidate_threshold.train --device cuda --seeds 17 29 43
bash feature_extractors/run.sh -m unittest scripts.s36_candidate_threshold.test_experiment -v
```


## S37: RiskHead 사전학습·고정과 타인 거리 보존

[S37 설명서](scripts/s37_staged_risk/README.md)는 S36 A/E 구조에서 단일/공동 입력,
RiskHead 고정/동시학습, 거리 보존 손실 유무를 분리한 8조건을 설명합니다.
모든 조건은 같은 seed의 사전학습 RiskHead로 시작합니다. 기본 사전학습 3회와
Selector 학습 24회이며, 실제 BCH·공개정보 공격·진행률/ETA를 포함합니다.

```bash
bash feature_extractors/run.sh -m scripts.s37_staged_risk.train --check-only --device cpu
bash feature_extractors/run.sh -u -m scripts.s37_staged_risk.train --device cuda --seeds 17 29 43
bash feature_extractors/run.sh -m unittest scripts.s37_staged_risk.test_experiment -v
```

## S38: 고정 RiskHead와 타인 거리 하위 꼬리 보존

[S38 설명서](scripts/s38_tail_constraints/README.md)에 현재 RiskHead/Selector 구조와
수식, 다음 8개 비교 조건을 정리했습니다. 각자/공동 입력에 대해 거리 보존 없음,
기존 쌍별 보존, 하위 5% 평균 거리의 고정 벌점, 적응형 승수를 비교합니다.
모든 조건은 같은 사전학습 RiskHead를 고정하며, 기존 검증 제약을 유지합니다.
진행률/ETA, TRAIN 꼬리 통계, VAL 성능과 거리의 관계, 공개정보 공격, 실제 BCH 평가를 포함합니다.

```bash
bash feature_extractors/run.sh -m scripts.s38_tail_constraints.train --check-only --device cpu
bash feature_extractors/run.sh -u -m scripts.s38_tail_constraints.train --device cuda --seeds 17 29 43
bash feature_extractors/run.sh -m unittest scripts.s38_tail_constraints.test_experiment -v
```


## S39: S37 A1/E1의 Selector 학습 개선

[S39 설명서](scripts/s39_selector_learning/README.md)는 고정 RiskHead·15개 후보 τ를
유지하면서 후보별 실제 비트 STE, 32비트 실패 경계 손실, 상대 모달리티 요약 입력을
각각 비교합니다. 각자/공동 입력 대조군 포함 8조건×3seed=24회이며, 기존 검증 제약,
실제 BCH·독립 공격 평가·진행률/ETA를 유지합니다.

```bash
bash feature_extractors/run.sh -m scripts.s39_selector_learning.train --check-only --device cpu
bash feature_extractors/run.sh -u -m scripts.s39_selector_learning.train --device cuda --seeds 17 29 43 --risk-epochs 50 --epochs 100
bash feature_extractors/run.sh -m unittest scripts.s39_selector_learning.test_experiment -v
```


## S40: 지문 비트 STE 유지와 타인 거리 분위수 정렬

[S40 설명서](scripts/s40_quantile_alignment/README.md)는 S39 비트 STE 대조군,
얼굴 기존 STE·지문 비트 STE 조합, 얼굴/양쪽의 직접 p05 보존 손실을 비교합니다.
각자/공동 입력으로 나누어 8조건×3seed=24회이며, 기존 VAL 제약과 공개정보 공격을
유지합니다. TRAIN 분위수, 검증 탈락 사유, 기울기 충돌, 실제 BCH 및 진행률/ETA를 기록합니다.

```bash
bash feature_extractors/run.sh -m scripts.s40_quantile_alignment.train --check-only --device cpu
bash feature_extractors/run.sh -u -m scripts.s40_quantile_alignment.train --device cuda --seeds 17 29 43 --risk-epochs 50 --epochs 100
bash feature_extractors/run.sh -m unittest scripts.s40_quantile_alignment.test_experiment -v
```


## S41: 공동 입력의 추가 가치 검증

[S41 설명서](scripts/s41_joint_value/README.md)는 S40 bothq 손실을 유지하고
독립 입력·폭을 늘린 독립 입력·전체 공동 입력·상대 등록 품질 요약을 비교합니다.
4조건×3seed=12회이며, 가상 대응 3개 suite는 36회입니다. 품질을 맞춘 보조 입력 교체,
등록 일관성 2×2 그룹, 실제 BCH·독립 공개정보 공격과 진행률/ETA를 함께 기록합니다.

```bash
bash feature_extractors/run.sh -m scripts.s41_joint_value.train --check-only --device cpu
bash feature_extractors/run.sh -u -m scripts.s41_joint_value.run_suite --device cuda --pairings original 29 43 --seeds 17 29 43 --risk-epochs 50 --epochs 100
bash feature_extractors/run.sh -m unittest scripts.s41_joint_value.test_experiment -v
```

## S42: S19-D 교사와 학습형 공개 코드 압축

[S42 설명서](scripts/s42_s19_compression/README.md)는 S19-D/last를 고정 교사로 사용하고,
고정 투영 A, 학습형 압축 B, 교사 성공 유지 손실을 추가한 C를 비교합니다.
등록 5장·질의 1장·고정 등록 비트·BCH t=32를 유지하며, 모달리티당 전체 코드
32/64/128비트와 3seed로 기본 27회 추가학습합니다. 모델별 공개 코드와 실제 BCH,
새 독립 공격자, 교사 성공 유지율, 진행률/ETA를 함께 기록합니다.

```bash
bash feature_extractors/run.sh -m scripts.s42_s19_compression.train --check-only --device cpu
bash feature_extractors/run.sh -u -m scripts.s42_s19_compression.train --device cuda --budgets 64 --seeds 17
bash feature_extractors/run.sh -u -m scripts.s42_s19_compression.train --device cuda --budgets 32 64 128 --seeds 17 29 43
bash feature_extractors/run.sh -m unittest scripts.s42_s19_compression.test_experiment -v
```

## S43: 등록·질의에서 독립적으로 τ를 생성하는 S19-D 변형

[S43 설명서](scripts/s43_s19_stateless/README.md)는 등록 5장과 질의 1장을
같은 모달리티별 S19-D head로 각각 처리합니다. 등록 비트도 등록 τ로 만들며,
검증 시 현재 입력으로 새 τ를 예측하므로 사용자별 τ를 저장하지 않습니다.
새 등록 실험이며 기존 등록 키를 유지하는 실험은 아닙니다. 기본 100 epoch×3seed,
진행률/ETA, 정상·타인 실제 BCH 비트 복원, 공개 syndrome만 보는 독립 공격을 포함합니다.

```bash
bash feature_extractors/run.sh -m scripts.s43_s19_stateless.train --check-only --device cpu
bash feature_extractors/run.sh -u -m scripts.s43_s19_stateless.train --device cuda --seeds 17
bash feature_extractors/run.sh -u -m scripts.s43_s19_stateless.train --device cuda --seeds 17 29 43
bash feature_extractors/run.sh -m unittest scripts.s43_s19_stateless.test_experiment -v
```

## S44: 기존 S19-D 가중치를 고정한 τ 입력 비교

[S44 설명서](scripts/s44_s19_frozen_tau/README.md)는 기존 고성능 D/last 체크포인트를
재학습 없이 사용합니다. 등록 기준 비트를 유지한 채 등록 기반 τ와 현재 입력 기반
τ를 비교하며, 등록 비트도 예측 τ로 생성하는 조건은 별도로 평가합니다. 질의 한 장을
동일하게 5번 복제해 원본 모델에 입력하고, 원래 S19 결과의 정확 재현·고정 가중치·
동일 평가 쌍·실제 BCH·진행률/ETA를 확인합니다.

```bash
bash feature_extractors/run.sh -m scripts.s44_s19_frozen_tau.run --check-only --device cpu
bash feature_extractors/run.sh -u -m scripts.s44_s19_frozen_tau.run --device cuda --seeds 17 29 43
bash feature_extractors/run.sh -m unittest scripts.s44_s19_frozen_tau.test_experiment -v
```

## 멀티모달 융합·해싱과 BCH(t=32) 비교

[통합 실험 안내와 결과표](reproduce_basline/COMPARISON.md)에 얼굴–지문 및 장문–장정맥의
MDH-FCA / MDH-BLA / GMU+MDH / PCA-ITQ, 내부 Concat 대조군과 Concat+DCCA를 정리했습니다.
실행 순서, 공통 조건, 모델 구조와 검사 명령도 포함합니다. 데이터셋·가중치·임베딩·
개인별 비트열·실행 결과는 커밋에서 제외합니다.

</details>
