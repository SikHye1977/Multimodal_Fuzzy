# 장문·장정맥: 동일 모달리티 DCCA 대조 실험

Concat+DCCA의 개선이 **서로 다른 두 모달리티의 정보** 때문인지,
**같은 정보에 DCCA 손실을 적용해도 얻는 효과**인지 비교한다.

프로젝트 루트에서 실행:

```bash
bash feature_extractors/run.sh -m reproduce_basline.palm_dcca_controls.run
```

장정맥 대조군만 먼저 실행하려면:

```bash
bash feature_extractors/run.sh -m reproduce_basline.palm_dcca_controls.run --modalities pv
```

## 비교 조건

| 입력 | DCCA 가중치 λ | 처리 |
|---|---|---|
| 장문+장정맥 | 0, 기존 VAL 선택값 1 | 잠긴 기존 Concat / Concat+DCCA 결과 재사용 |
| 장정맥+장정맥 | 0, .01, .1, 1 | 새 학습 |
| 장문+장문 | 0, .01, .1, 1 | 새 학습 |

기본 실행은 **2개 입력 조건 × λ 4개 × seed 3개 = 24개 모델**을 학습한다.
`--modalities pv`는 12개 모델을 학습한다. 기존 융합 모델은 재학습하지 않는다.

각 입력 조건에서 다음을 사전에 정한 별도 비교로 보고한다.

1. `zero`: λ=0. 같은 모달리티에서 DCCA 없이 얻는 복구 성능.
2. `fixed`: 기존 장문+장정맥의 VAL 선택 λ=1과 동일한 손실 가중치.
3. `tuned`: 양수 후보 .01/.1/1 중 해당 입력 조건의 VAL 결과로 선택한 λ.

`fixed`는 입력 정보 외의 차이를 최소화한다. `tuned`는 각 입력 조건에 같은
하이퍼파라미터 탐색 기회를 준다. λ는 시드마다 따로 고르지 않고 세 시드의
VAL 결과로 모달리티별 하나를 선택한다. 두 선택이 같은 체크포인트를 가리키면
평가는 한 번만 하고 두 비교 이름으로 표시한다. 독립된 반복으로 세지 않는다.

λ=0도 재학습하므로 기존 단일모달 실험 결과 폴더가 없어도 실행 가능하다.
이전 결과를 덮어쓰거나 시험 성능으로 λ를 다시 선택하지 않는다.

## 구조

```text
고정 추출기의 임베딩 x (512D)
  ├─ 독립 분기 A: ×sqrt(512) → Linear 512→128 → GELU → Linear 128→32 → u
  └─ 독립 분기 B: ×sqrt(512) → Linear 512→128 → GELU → Linear 128→32 → v

                         DCCA(u, v) — 학습 손실에만 사용
  [u; v] 64D → Linear 64→512 → ReLU → Linear 512→512
             → threshold 0 → 512비트 → 기존 BCH t=32
```

양쪽 분기는 **같은 임베딩 x**를 받되 가중치는 독립이다. 같은 손의 서로 다른
촬영본 두 장을 넣는 구조가 아니며, 입력 영상 장수도 늘지 않는다.
기존 코드의 `face`, `finger` 분기 이름은 슬롯 이름으로만 재사용한다.

학습은 기존 `palm_dcca.run.train`을 그대로 호출한다:

`L = CE + .01 × quantization + .01 × balance + λ × DCCA`

기존 MDH 양자화·균형 항의 배치 합 스케일도 유지한다. DCCA는 ridge=.001,
32개 정준 성분의 평균 상관을 높이는 손실이다. 동일 모달리티 분기의 높은
상관은 두 생체 모달리티 사이의 상관이 아니다.

파라미터 수, 초기 가중치, 배치 순서, 손실 계산, optimizer, 검증 선택 규칙을
기존 Concat과 맞춘다. 학습 파라미터 495,028개, 추론 435,520개이다.
학습용 116개 손 분류기는 추론에서 사용하지 않는다. 사용자 ID는 입력이 아니다.

## 고정 프로토콜

- 기존 CompNet/LaKNet 임베딩 캐시 재사용. 추출기 추가학습 없음.
- TRAIN 58명 / VAL 20명 / TEST 20명, 같은 사람의 양손은 같은 분할.
- 등록 5장 unit embedding 평균을 재정규화한 뒤 모델에 입력. 질의 1장.
- 같은 등록·질의 계획, 512비트, threshold 0, BCH t=32.
- seed 17/29/43, 100 epochs, Adam lr=.001, weight decay=1e-5, clip=5.
- batch 32개 손(등록+질의 64행), epoch당 4 rounds, beta 1→2→5→10.
- VAL guard: 타인 ≤32 비율≤.001, 타인 평균 HD≥96, 가변 비트≥256,
  상수 코드 ≤32 비율≤.01. guard 통과 우선, 손별 복구 비율·오류·EER 순으로 선택.
- epoch 0은 진단만 한다. 모든 epoch/λ 선택을 잠근 뒤 TEST를 추론한다.
- TEST 실제 BCH 호출: 동일 손 199쌍, 타인 7,562쌍, 같은 사람 반대 손 199쌍/seed.

원본 참조 실행:
`reproduce_basline/results/palm_dcca_20261130_172042_663419`

추출기 캐시, 데이터 분할, 등록·질의 계획, 기존 체크포인트 및 핵심 구현의
해시를 확인한다. 기존 실행 뒤 보고서 표기만 수정된 trainer는 원본 소스 사본의
해시를 확인하고, 보고서 함수를 제외한 실행 구문 전체가 같은지 검사한다.
학습 코드가 달라지면 중단한다. 현재 소스, 설정, 입력 해시도 새 결과에 기록한다.

## 출력과 해석

진행률·학습 남은 시간 및 BCH 단계 남은 시간을 터미널과 `progress.log`에 표시한다.
새 결과는 `reproduce_basline/results/palm_dcca_controls_<timestamp>/`에 저장한다.

- `REPORT.md`: 평균 비트 오류, 실제 BCH 복구율, 타인 거리/복구율, VAL guard.
- `comparison.csv/json`, `aggregate.json`: 시드별 결과와 평균/표준편차.
- `paired_changes.json`: 동일 λ/동일 탐색 예산 비교, DCCA 추가 효과,
  사람 단위 bootstrap 95% 구간, 질의별 성공을 얻거나 잃은 건수.
- `validation_candidates.json`, `selection_complete.json`: 선택 근거와 TEST 이전 잠금.
- `training/`: epoch0 진단, 선택 체크포인트, 학습 이력.
- `evaluation/`: 실제 BCH 결과, 비공개 등록·질의 비트, 거리, 공개 sketch.
- `source/`, `config.json`, `plans.json`: 코드 사본과 재현 설정.

bootstrap은 같은 질의의 시드를 먼저 평균한 뒤 TEST 사람 20명을 묶어 재표집한다.
시드 반복을 새로운 사람 반복으로 취급하지 않는다. 여러 탐색적 비교에 대한
보정 없는 구간이며, 이미 관찰한 시험 집단의 후속 결과라는 한계가 있다.

장문+장정맥이 두 단일모달 DCCA 대조군을 넘으면 공동 정보의 기여를 뒷받침한다.
장정맥+장정맥 DCCA가 같은 수준이면 기존 개선은 손실 효과로 설명될 수 있다.
타인 복구율과 비트 다양성을 함께 판단해야 한다. 전체 FE 키 복구나 공개
보조정보에 대한 암호학적 보안 증명을 수행하는 실험은 아니다.

## 동작 검사

```bash
bash feature_extractors/run.sh -m reproduce_basline.palm_dcca_controls.run --check-only
bash feature_extractors/run.sh -m unittest reproduce_basline.palm_dcca_controls.test_experiment
bash feature_extractors/run.sh -m reproduce_basline.palm_dcca_controls.run --smoke
```

smoke는 두 입력 조건·전체 λ 후보·seed 1개·2 epochs로 연결을 검사한다.
기존 100-epoch 융합 결과와 합치지 않고 `SMOKE_` 폴더로 분리한다.
본 실험은 위 실행 명령으로 별도 시작한다. 데이터·캐시·결과·가중치는 Git 제외를 유지한다.
