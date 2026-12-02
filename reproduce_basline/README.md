# 기존 표현 생성 baseline + BCH t=32

기존 논문의 **표현 생성·이진화 부분을 공통 조건으로 수정한 비교 실험**이다.
원논문의 전체 인증 시스템이나 보고 성능을 그대로 재현했다고 표현하지 않는다.
폴더 이름 `reproduce_basline`은 요청한 철자를 유지했다.

## 공통 조건

- 고정 ArcFace-IResNet50 얼굴 / DeepPrint 지문 임베딩, 각각 512차원.
- `feature_extractors/results/full_dataset_check`의 기존 캐시를 읽는다. 새 추출·다운로드·원본 변경은 없다.
- 등록: 모달리티별 **5장의 임베딩 산술평균**, 질의: **각 1장**. 평균 후 재정규화하지 않는다.
- 등록·질의는 같은 모델에 **독립적으로** 입력한다. 질의 forward에 등록 임베딩·등록 비트·등록 tau를 전달하지 않는다.
- 하나의 공동 512비트 출력. 실수 출력의 **0 이상을 1**, 나머지를 0으로 이진화한다.
- 프로젝트 `BCH/BCH.cpp`를 그대로 컴파일: GF(2^10), 모코드 1023, 512좌표 단축, **t=32 고정**.
- 등록 비트의 신드롬 sketch를 생성하고, 질의 비트 + sketch만으로 복구한다.
- 공개 사용자 정보는 BCH sketch **80바이트=640비트**. 이는 직렬화 길이이며 독립 제약 수나 비밀성의 비트 수가 아니다.
- 실제 등록 **512비트의 완전 일치 복구**를 측정한다. 완성된 FE·seed 기반 extractor·최종 암호 키 생성 실험은 아니다.

## 비교 대상

| 이름 | 표현 생성 구조 | 학습 |
|---|---|---|
| `mdh_fca` | 각 512→1024 ReLU → 연결 2048 → FC512 ReLU → 해싱512 | MDH 분류·양자화·균형 손실 |
| `mdh_bla` | 각 512→64 ReLU → 외적4096 → FC512 ReLU → 해싱512 | 같은 MDH 손실 |
| `gmu_mdh` | 각 512→64 tanh, 입력 연결1024→64 sigmoid gate → 가중합64 → FC512 ReLU → 해싱512 | GMU에 MDH 손실을 결합한 비교용 수정 |
| `itq` | 연결1024 → TRAIN 평균 제거·PCA512 → 학습 직교회전512 → 부호 이진화 | PCA + ITQ 50회; 신원 정답 미사용 |
| `pca_sign` | 동일 TRAIN PCA512 → 부호 이진화 | PCA만 추정, ITQ의 회전 효과 대조군 |
| `random_projection` | 연결1024 → 고정 Gaussian 투영512 → 부호 이진화 | 없음, 공개 공통 seed614 |
| `raw_face` | 얼굴 임베딩512 → 부호 이진화 | 없음, 단일 모달리티 진단 |
| `raw_finger` | 지문 임베딩512 → 부호 이진화 | 없음, 단일 모달리티 진단 |

### 출처와 재현 범위

- **MDH:** [Talreja et al., Learning to Authenticate with Deep Multibiometric Hashing and Neural Network Decoding](https://arxiv.org/abs/1902.04149), II-A 및 III-A, 식 (2)–(6).
  FCA/BLA 결합과 해싱 목적을 사용한다. 원논문의 VGG19 얼굴·홍채 추출기, NND 및 코드워드 정답 생성은 포함하지 않는다.
  신드롬 BCH로 후단을 통일한 **MDH representation adaptation**이다.
- **GMU:** [Arevalo et al., Gated Multimodal Units for Information Fusion](https://arxiv.org/abs/1702.01992), 3.1절.
  원논문은 영화 장르 분류이며 생체 비트 복구 모델이 아니다. GMU의 결합식을 사용하고 해싱·BCH를 추가했다.
- **ITQ:** [Gong & Lazebnik, Iterative Quantization](https://slazebni.cs.illinois.edu/publications/cvpr11_small_code.pdf), 2절.
  PCA 기반 비지도 ITQ를 융합 임베딩에 적용한다. CCA 기반 지도 버전은 포함하지 않는다.
- `Deep Hashing for Secure Multimodal Biometrics`의 관련 FCA/BLA는 MDH 계열과 중복된다.
  사용자 보유 비트 선택 키·RS 후단을 생략하고도 원논문 전체를 재현했다고 부르지 않는다.
- 2025년 Deep multi-biometric fuzzy commitment 연구의 Hadamard/RS·재배열 조합은 본 suite에 포함하지 않았다.
  동일한 비트 순열은 해밍거리를 바꾸지 않으므로 단일 BCH에 재배열만 넣어 별도 개선 방법으로 세지 않는다.

자세한 유지/변경 사항은 `SOURCES.json`에 기록했다. 기존 S45/S46 결과를 덮어쓰거나 해당 신경망 복호기를 import하지 않는다.
데이터 분할·BCH 연결·평가 유틸리티는 S46의 검증된 코드를 바탕으로 이 폴더에 분리했다.

## 신경망 학습 설정

학습형 3조건 × seed17·29·43, 각 100 epoch, Adam lr=0.001, weight_decay=1e-5,
batch=32가 기본이다. 각 사용자에서 epoch당 질의 4개를 뽑으며 등록·질의가 함께 들어가 손실의 표본 수는 보통 64다.
같은 seed의 모든 신경망은 동일한 사용자/등록 구성/질의 순서를 사용한다.
각 모달리티 입력은 전역 상수 sqrt(512)를 곱해 수치 규모를 맞춘다. 이 값은 사용자별 정보가 아니다.
파라미터 수는 방법마다 다르며 `parameters.json`에 기록한다.

학습 출력 `o=tanh(beta*raw)`에 대해 다음 MDH 식을 사용한다.

```text
E1 = mean cross_entropy(classifier(o), training_identity)
E2 = -sum_over_samples_and_bits(o^2) / 512
E3 = sum_over_samples(mean_over_bits(o)^2)
loss = E1 + 0.01 E2 + 0.01 E3
```

E2/E3는 논문 식대로 표본 방향으로 합한다. E3는 **각 표본 내부 0/1 균형**이며
좌표별 population balance나 비트 독립성 보장이 아니다. beta는 1→2→5→10을 같은 길이의 epoch 구간에 적용한다.
원논문의 수렴 후 beta 증가를 고정 예산 일정으로 바꾼 것이며, 이 설정·학습률은 원저자 기본값으로 주장하지 않는다.
`≤32` 거리 손실, 음성 쌍 margin, S46의 radius 추가학습은 **사용하지 않는다**.
신원은 분류 정답과 쌍 구성에만 쓰고 입력에는 넣지 않는다. BCH에는 역전파하지 않는다.

PCA/ITQ는 TRAIN 고정 calibration pool(기본 1,760행)을 사용한다. 사용자마다 등록 평균과 질의의 비중이 같고,
사용자별 표본 수도 같다. PCA는 한 번 추정해 PCA-sign/모든 ITQ seed에 공유하며 검증·시험 자료는 적합에 사용하지 않는다.
ITQ의 seed별 초기 직교회전은 다르고 50회 갱신한다. ITQ는 train 양자화 목적만 사용하며 최종 반복을 평가한다.

## 분할과 데이터 한계

MUCT 276명·3,755장 / UareU 실제 **7명·65손가락·520장**의 캐시 완전성을 검사한다.
얼굴 TRAIN/VALIDATION/TEST 220/28/28명, 지문 실제 참여자 5/1/1명이다.
동일 사람의 모든 손가락을 같은 분할에 둔다. 두 데이터셋 간 대응은 실제 동일인이 아닌 **가상 대응**이다.

VALIDATION/TEST마다 28개 등록과 84개 정상 질의, 2,268개 타인 쌍이 있다.
각 손가락은 등록 5촬영과 나머지 질의 3촬영으로 나누고, 같은 손가락이 여러 가상 사용자에 쓰여도 이 분리를 유지한다.
TEST 지문 참여자는 1명이므로 **다른 실제 지문 참여자에 대한 FAR은 측정 불가(null)**이며 0%로 표시하지 않는다.
같은 손가락·다른 얼굴과 서로 다른 손가락·다른 얼굴은 따로 보고한다.
이 프로젝트에서 이미 반복 사용한 split의 **탐색 실험**이다. seed 표준편차는 사람 단위 일반화 불확실성 전체가 아니다.

## 체크포인트와 평가

- `best_eer`: VALIDATION EER가 가장 낮은 checkpoint. 주 비교 결과.
- `best_recovery`: VALIDATION ≤32 비율이 가장 높은 checkpoint. 별도의 보조 결과.
- 두 선택 모두 타인 ≤32 ≤0.1%, 타인 평균거리 ≥96, 가변 좌표 ≥256, 상수 추측 ≤32 ≤1%를 통과한 epoch를 우선한다.
  전부 미통과하면 진단용 결과를 남기며 `guard_passed=false`로 표시한다. 이 검사는 보안 증명이 아니다.
- epoch0은 `initial.pt` 및 history에만 보관한다. 학습한 모델의 후보는 epoch1부터다. 마지막은 `last.pt`로 별도 보관한다.
- 모든 신경망/ITQ 학습 및 선택을 끝내고 checkpoint SHA256을 고정한 뒤 TEST를 실행한다.
  TEST 최고 seed를 선택하지 않고 모든 seed의 평균과 모집단 표준편차를 보고한다.
- 정상 평균/표준편차/중앙값/P90/P95, ≤32 달성률, 해밍거리 히스토그램, 실제 BCH 정확 복구율을 저장한다.
- 타인 복구율, 틀린 후보 반환율, 한쪽 모달리티 교체·누락 진단, 상수 추측 진단을 함께 저장한다.
- 공개 sketch와 평가용 비트 파일을 분리한다. `codes_private.npz`는 연구 평가 자료이며 공개 배포 대상이 아니다.
- 같은 신원의 평균이 32 미만이어도 복구율은 낮을 수 있다. `genuine_exact_BCH`와 `genuine_within32`를 함께 읽는다.

## 실행

프로젝트 루트에서 실행한다. 기존 환경을 사용하며 패키지/드라이버를 설치하지 않는다.

```bash
cd /home/uxm2/hsh/2026_2/multimodal_biometric

# 데이터·분할 확인만 수행; 파일 생성·학습 없음
bash reproduce_basline/run_suite.sh --check-only

# 기본 전체 실험: 학습형 3종×3seed + ITQ 3seed + PCA/고정 대조군
bash reproduce_basline/run_suite.sh --device cuda

# GPU를 사용할 수 없으면 CPU 명시
bash reproduce_basline/run_suite.sh --device cpu

# 1 seed로 먼저 전체 방법을 비교
bash reproduce_basline/run_suite.sh --device cuda --seeds 17

# 실제 데이터로 구조·BCH 경로만 짧게 검사 (성능 보고에 사용 금지)
bash reproduce_basline/run_suite.sh --smoke --device cpu

# 수학식·분할·BCH t=32 경계 검사
bash feature_extractors/run.sh -m unittest reproduce_basline.test_baselines -v
```

`--device auto`가 기본이며 사용 가능한 장치를 출력한다. 명시한 `--device cuda`가 불가능하면 오류를 내며 CPU로 몰래 바꾸지 않는다.
진행률과 단계별 남은 시간, 남은 신경망 학습 추정 시간을 터미널 및 `progress.log`에 출력한다.
신경망 학습 ETA에 ITQ 및 최종 BCH 시간이 포함되지 않는다고 표시한다. 중간 학습 재개 기능은 없다.

결과는 `reproduce_basline/results/baseline_<시각>/`에 별도로 저장하며 smoke는 `SMOKE_<시각>/`이다.

| 파일 | 용도 |
|---|---|
| `summary.md` | TEST seed 평균·표준편차 요약 |
| `aggregate.csv` / `comparison.csv` | 방법별 집계 / 개별 실행 수치 |
| `status.json` / `progress.log` | 완료·실패 상태 및 진행률·ETA |
| `config.json`, `source/`, `selection_complete.json` | 설정·환경·입력/소스/체크포인트 해시 |
| `*_protocol.json`, `participants.json`, `pca_training_pool.json` | 실제 분할·등록·질의·적합 표본 |
| `*_seed*/history.csv` | 학습/검증 추이 또는 ITQ 목적함수 |
| `evaluation/**/metrics.json` | 세부 복구·구분·교체 진단 |
| `evaluation/**/distance_histograms.npz` | 해밍거리 분포 |
| `evaluation/**/public_sketch.npz` / `codes_private.npz` | 공개 가능한 sketch / 비공개 평가용 비트 |
