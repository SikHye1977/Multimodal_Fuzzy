# 학습형 장문·장정맥 단독 Hashing Head와 융합 비교

프로젝트 루트에서 본 실험 실행:

```bash
bash feature_extractors/run.sh -m reproduce_basline.palm_unimodal.run
```

기본 실행은 아래 **6개 단일모달 조건 × seed 3개 = 18개 모델**을 학습하고,
이전 실험의 Concat / Concat+DCCA / Gated / Gated+DCCA 결과를 함께 비교한다.
기존 융합 모델은 재학습하거나 다시 선택하지 않는다.

| 조건 | 실제 사용하는 정보 | 구조 |
|---|---|---|
| `pp_single` | 장문만 | 단일 분기 + Hashing Head |
| `pv_single` | 장정맥만 | 단일 분기 + Hashing Head |
| `pp_concat_control` | 장문만 | 기존 Concat 양쪽 분기에 같은 장문 입력 |
| `pv_concat_control` | 장정맥만 | 기존 Concat 양쪽 분기에 같은 장정맥 입력 |
| `pp_gated_control` | 장문만 | 기존 Gated 양쪽 분기에 같은 장문 입력 |
| `pv_gated_control` | 장정맥만 | 기존 Gated 양쪽 분기에 같은 장정맥 입력 |

주 비교 2개만 실행하려면:

```bash
bash feature_extractors/run.sh -m reproduce_basline.palm_unimodal.run \
  --conditions pp_single pv_single
```

모든 모델의 `forward`는 **한 개의 임베딩만** 받는다. 모달리티 선택은 모델 호출
직전에 고정된다. 대조군은 같은 벡터를 두 개의 독립 학습 분기에 전달하며,
다른 모달리티의 정보는 사용하지 않는다. 입력을 두 번 쓴 대조군도 멀티모달로
분류하면 안 된다. Concat/Gated 대조군은 실제 융합 모델과 파라미터 수 및
초기 가중치가 정확히 같아서 모델 용량 효과를 점검할 수 있다.

## 구조와 학습

단일 분기:

```text
고정 CompNet(장문) 또는 고정 LaKNet(장정맥)
  → unit 512D embedding
  → ×sqrt(512)
  → Linear 512→128 → GELU → Linear 128→32
  → Linear 32→512 → ReLU → Linear 512→512
  → threshold 0 → 512-bit code → 기존 BCH t=32
```

학습 중에만 `tanh(beta*logits) → 116개 손 분류기`를 사용한다. 분류기는 실제
추론에 필요하지 않으며 추론 파라미터 수에서 제외한다. 동일인/손 ID는 분류
정답이며 모델 입력이 아니다. 신원을 새로 등록할 때 모델을 재학습하지 않는다.

기존 융합 실험과 동일한 MDH 손실을 사용한다:

`L = CE + 0.01*(-sum(soft_bits²)/512) + 0.01*sum(mean_bits(soft_bits)²)`

양자화/균형 항은 기존 코드와 같이 배치 합이며, 임의로 배치 평균으로 바꾸지
않는다. 단일모달에는 DCCA 손실을 추가하지 않는다. DCCA 효과 자체는 기존
Concat↔Concat+DCCA, Gated↔Gated+DCCA에서 확인한다. DCCA 모델과 단일모달
대조군의 비교에는 입력 정보와 DCCA 손실의 차이가 모두 있다는 점을 기록한다.

학습 조건은 `--reference-run`의 설정을 자동으로 계승한다:

- 기본 reference: `reproduce_basline/results/palm_dcca_20261130_172042_663419`
- seed 17/29/43, 100 epochs, Adam lr .001, weight decay 1e-5, grad clip 5.
- batch 32개 손, 등록 평균+질의 한 장으로 64행, epoch당 4 rounds.
- beta 1→2→5→10. 같은 seed/epoch에서는 이전과 같은 등록 선택 및 query batch.
- VAL guard: 타인 ≤32 수락률≤.001, 타인 평균 거리≥96,
  가변 비트≥256, 상수 코드 수락률≤.01.
- guard 통과를 우선하고 VAL 손별 평균 ≤32 비율, 평균 오류, EER 순으로 선택.
  epoch 0은 진단만 하며 선택에서 제외한다. 실패한 guard도 숨기지 않고 보고한다.

## 데이터와 평가

기존 `palm_tau0_20261130_162649`의 frozen embedding cache를 사용한다.
CompNet/LaKNet 재학습·이미지 전처리·패키지 설치는 없다.
LaKNet을 학습시킨 **TRAIN 58명 / VAL 20명 / TEST 20명** 분할을 그대로 지킨다.
두 손은 같은 사람 분할에 묶는다. 중복 제거 후 1,954개 대응 ROI 쌍이며,
같은 사람·손·촬영 번호를 대응시킨다. 촬영 번호는 날짜/세션을 의미하지 않는다.

등록: 같은 손 5개의 unit embedding 평균을 다시 정규화한 후 신경망에 입력.
질의: 등록에 사용되지 않은 한 장의 embedding을 입력.
평균은 비선형 head 적용 **이전**에 수행한다. 시험은 40개 손, 진짜 비교 199쌍,
다른 사람 비교 7,562쌍, 같은 사람 반대 손 비교 199쌍이다.

실제 BCH `recover(query_bits, helper)`를 호출한 뒤 등록 비트와 완전 일치를
평가한다. ≤32 비율만으로 실제 복구를 추정하지 않는다. 전부 0/1인 코드
공격, 가변 비트, EER, 잘못 복원된 후보도 기록한다. 이 실험은 등록 비트 복원
평가이며 전체 FE 및 공개 보조정보에 대한 보안 증명은 아니다.

기존 결과를 불러올 때 캐시/추출기 해시, 사람 분할, 등록·질의 계획,
잠긴 체크포인트, 모델·손실·BCH 구현 일치를 확인한다. 달라지면 실행을 중단한다.
새 모델의 모든 checkpoint 선택을 먼저 잠근 뒤 TEST를 평가한다. 같은 시험
인물에 대한 후속 비교이므로 탐색적 결과이며, 최종 기여는 별도 분할/데이터로
검증해야 한다. CompNet 외부 사전학습 인물 중복은 독립적으로 확인되지 않았다.

각 융합 모델을 장문/장정맥 단일 분기 및 같은 구조의 단일모달 대조군과 각각
비교한다. 시험에서 가장 유리한 대조군을 사후 선택하지 않는다. 동일 seed·동일
query의 차이를 구하고, 20명 단위 cluster bootstrap 1,000회로 구간을 계산한다.
반복 seed를 독립적인 사람으로 취급하지 않는다.

## 검증과 출력

```bash
bash feature_extractors/run.sh -m reproduce_basline.palm_unimodal.run --check-only
bash feature_extractors/run.sh -m unittest reproduce_basline.palm_unimodal.test_experiment
bash feature_extractors/run.sh -m reproduce_basline.palm_unimodal.run --smoke
```

`--smoke`는 6개 조건 × seed 1개 × 2 epochs만 실행한다. 짧게 학습한 모델과
본 융합 실험의 성능을 비교하지 않도록, smoke 표에는 기존 융합 결과를 넣지 않는다.
성능 비교/보고서 경로는 단위 테스트에서 별도로 검증한다.

터미널과 `progress.log`에 진행상황/남은 시간이 출력된다. 기본 CPU 실행이다.
새 결과는 `reproduce_basline/results/palm_unimodal_<timestamp>/`에 저장한다:

- `REPORT.md`: 10개 조건의 비교표와 융합−단일모달 차이.
- `comparison.csv`, `comparison.json`, `aggregate.json`: seed별/평균 결과.
- `paired_changes.json`: 같은 시험 사람을 묶은 차이의 bootstrap 구간.
- `selection_complete.json`: TEST 평가 전에 잠근 checkpoint 목록.
- `training/`: epoch0 진단, 학습 이력, initial/best checkpoint.
- `evaluation/`: BCH 결과, 비공개 등록·질의 비트, 해밍 거리, 공개 sketch.
- `config.json`, `source/`: 입력/기존 결과/소스 해시와 코드 사본.

원 데이터와 기존 결과는 변경하지 않는다. 결과·캐시·비트·가중치는 Git 제외를
유지하며, 이번 소스 파일만 공개 목록에 추가한다. 본 실험은 실행 명령어로 별도 시작한다.
