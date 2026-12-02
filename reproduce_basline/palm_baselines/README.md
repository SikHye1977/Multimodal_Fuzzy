# 장문·장정맥 외부 베이스라인

고정 CompNet/LaKNet 임베딩을 MDH-FCA, MDH-BLA, GMU+MDH, PCA-ITQ에 입력하여
기존 Concat+DCCA와 비교한다. 원논문의 전체 인증 시스템을 재현하는 것이 아니라
`reproduce_basline/models.py`의 기존 표현 생성 구현을 재사용한다.
출처와 원논문 대비 변경사항은 상위 `SOURCES.json`에 있다. MDH의 NND는 포함하지 않는다.

```bash
cd /home/uxm2/hsh/2026_2/multimodal_biometric
bash feature_extractors/run.sh -m reproduce_basline.palm_baselines.run
```

## 고정 조건

- TRAIN 58명 / VAL 20명 / TEST 20명, 같은 사람 양손은 같은 분할.
- 기존 `palm_tau0_20261130_162649`의 두 512차원 임베딩 캐시만 사용.
- 손별 등록 5장 unit embedding 평균을 재정규화한 뒤 모델에 입력, 질의 1장.
- 출력 512비트, threshold 0, 기존 BCH t=32. 실제 등록 비트 정확 복원 평가.
- 신경망 3종 × seeds 17/29/43 × 100 epochs. Adam .001, weight decay 1e-5,
  grad clip 5, 32개 손 배치, epoch 4 rounds, beta 1→2→5→10.
- 동일 epoch의 등록 계획과 seed별 배치 순서는 기존 Concat+DCCA와 같다.
- MDH 분류·양자화·표본 내부 비트 균형 손실. 새 DCCA/radius loss는 넣지 않는다.
- VAL guard를 우선하고 손별 ≤32 비율, 평균 오류, EER 순으로 epoch 선택.
  epoch 0은 진단만 한다. 모든 모델 선택을 잠근 뒤 TEST를 평가한다.
- 타인 평균 거리, 타인 복원, 상수 코드, 한쪽 모달리티 교체도 함께 평가한다.
  교체는 이전 실험과 같은 seed1851의 질의당 타인 한 명이다.

## 모델

| 모델 | 표현 생성 |
|---|---|
| MDH-FCA | 각 512→1024 ReLU, Concat2048→512 ReLU→Hash512 |
| MDH-BLA | 각 512→64 ReLU, outer product4096→512 ReLU→Hash512 |
| GMU+MDH | 각 512→64 tanh, 원 입력 연결1024→gate64 sigmoid, 가중합64→512 ReLU→Hash512 |
| PCA-ITQ | 연결1024→TRAIN 중심화/PCA512→학습 직교회전512→sign |
| PCA-sign | 같은 PCA, 회전 없음. 보조 기준으로 1회 평가 |

PCA/ITQ는 학습 116개 손 각각에 대해 첫 8개 학습 등록 계획의 등록 평균과 질의
1개를 모아 1,856행을 만든다. 손별 가중치와 등록/질의 가중치가 같다.
PCA는 한번 적합해 공유하고 ITQ는 3개 초기 회전에서 50회씩 반복한다.
검증/시험은 PCA·회전 적합에 사용하지 않는다. ITQ는 최종 반복을 평가하며
VAL guard는 진단만 하고 시험 결과를 보고 반복 횟수를 바꾸지 않는다.

총 신규 평가 모델은 신경망 9개 + ITQ 3개 + PCA-sign 1개 = 13개다.
기존 Concat/Concat+DCCA의 고정된 6개 결과를 함께 보고한다. 모델 크기는 다르다.
기존 제안 모델은 DCCA λ 탐색을 거쳤지만 이번 외부 모델에는 별도 손실 가중치
탐색을 하지 않았다. 같은 하이퍼파라미터 최적화 예산이라고 주장하지 않는다.

## 결과

`reproduce_basline/results/palm_baselines_<timestamp>/`에 새로 저장한다.

- `REPORT.md`, `aggregate.json`, `comparison.csv/json`: 성능 및 모델 크기 비교.
- `paired_changes.json`: 제안−외부 baseline의 복구율/오류 차이, 사람 단위 구간.
- `training/`: 학습 이력, 초기 및 VAL 선택 모델. 선형 모델 적합 이력.
- `selection_complete.json`: 시험 전 선택 잠금, 체크포인트 해시.
- `evaluation/`: BCH 평가, 교체 진단, 비공개 코드·거리, 공개 sketch.
- `pca_training_pool.json`, `pca_fit.json`: TRAIN 적합 표본과 PCA 진단.
- `source/`, `config.json`, `plans.json`: 소스 사본, 입력/참조 해시와 설정.

같은 TEST 사람을 반복 사용한 탐색 실험이며, bootstrap 구간은 다중비교 보정을
하지 않는다. BCH 복구율은 전체 FE 키 복구나 암호학적 보안 강도의 증명이 아니다.
CompNet 사전학습과 현 데이터의 인물 중복은 별도 확인되지 않았다.
이미지, 기존 결과, 추출기, 환경은 변경하지 않는다. 결과·가중치는 Git에서 제외한다.

## 검사

```bash
bash feature_extractors/run.sh -m reproduce_basline.palm_baselines.run --check-only
bash feature_extractors/run.sh -m unittest reproduce_basline.palm_baselines.test_experiment
bash feature_extractors/run.sh -m reproduce_basline.palm_baselines.run --smoke
```

smoke는 seed 1개, 신경망 2 epochs, ITQ 2회로 동작만 검사한다.
PCA 차원 조건 때문에 적합 표본은 동일하게 유지하며 본 융합 결과와 합치지 않는다.
진행률과 단계별 남은 시간은 터미널 및 `progress.log`에 표시한다.
