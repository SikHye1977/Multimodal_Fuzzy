# 얼굴–지문 / 장문–장정맥 BCH 복구 비교

고정된 특징 추출기에서 얻은 두 512차원 임베딩을 융합하고, 512차원 실수 출력을
threshold 0으로 이진화한 뒤 기존 BCH(t=32)로 등록 비트열을 복원한다.
외부 논문의 표현 생성 방식을 이 조건에 맞춘 구현이며, 원논문 전체 인증 시스템의
재현은 아니다. MDH의 neural network decoder는 사용하지 않는다.

## 비교 결과

단위는 실제 BCH의 등록 비트열 완전 복구율(%). TEST로 모델을 선택하지 않았다.

| 구분 | 모델 | 얼굴–지문 | 장문–장정맥 |
|---|---|---:|---:|
| 외부 베이스라인 | MDH-FCA | **86.76** | 78.39 |
| 외부 베이스라인 | MDH-BLA | 49.54 | 83.42 |
| 외부 베이스라인 | GMU+MDH | 49.54 | 66.67 |
| 외부 베이스라인 | PCA-ITQ | 0.28 | 7.37 |
| 내부 대조군 | 제안 구조에서 DCCA 제외 | 75.28 | 79.40 |
| 제안 방법 | Concat+DCCA | 84.35 | **85.59** |

- 얼굴–지문: MUCT 얼굴과 Dryad 2D 오른손 검지를 가상 대응한다. 149명씩 사용하며
  실제 사람 기준 TRAIN/VAL/TEST=89/30/30. 등록 3장 평균(추가 정규화 없음), 질의 1장.
  분할 내 대응 seed 17/29/43 × 학습 seed 17/29/43의 평균이다. 실제 동일인의 얼굴·지문이 아니다.
- 장문–장정맥: 파일명의 사람·손·촬영 번호로 짝지은 ROI. 98명, TRAIN/VAL/TEST=58/20/20.
  같은 사람의 양손은 같은 분할에 둔다. 등록 5장 평균을 재정규화하고 질의는 1장씩 사용한다.
  학습 seed 17/29/43의 평균이며, 시험은 40개 손과 정상 199쌍이다.
- 얼굴–지문 특징 추출기는 ArcFace-IResNet50 / DeepPrint(flx), 장문–장정맥은
  CompNet / LaKNet이다. LaKNet은 해당 TRAIN 사람들로 먼저 학습하고 VAL로 선택한 뒤 고정했다.
  `feature_extractors/PALM_SMOKE.md`의 무학습 LaKNet은 더 이른 동작 검사에만 해당한다.
- 데이터, 등록 장수와 평균 정규화 방식이 달라 두 열의 절대 성능을 직접 비교하지 않는다.

## 모델과 구현 위치

| 모델 | 투영 / 융합 | 해싱 | 코드 |
|---|---|---|---|
| MDH-FCA | 각각 512→1024 ReLU, 연결 2048D | 2048→512 ReLU→512 | `models.py` |
| MDH-BLA | 각각 512→64 ReLU, 외적 64×64→4096D | 4096→512 ReLU→512 | `models.py` |
| GMU+MDH | 각각 512→64 tanh, 원 입력 연결1024→게이트64, 가중합64D | 64→512 ReLU→512 | `models.py` |
| PCA-ITQ | 연결1024→TRAIN PCA512→직교 회전512 | sign(0) | `models.py` |
| 내부 Concat / 제안 Concat+DCCA | 각각 512→128 GELU→32, 연결64D | 64→512 ReLU→512 | `dcca_fusion/models.py` |

신경망은 MDH 신원 분류·양자화·표본 내부 비트 균형 손실을 사용한다.
제안 방법은 두 32D 투영에 DCCA 손실을 추가한다. 내부 대조군과 제안 방법의
추론 구조·파라미터 수는 동일하며, DCCA는 학습 시에만 계산한다.
사용자 ID는 학습 정답일 뿐 모델 입력이 아니다. 추론은 현재 두 임베딩만 받는다.
개인별 tau를 저장하지 않으며, 32비트 반경은 모델 선택과 평가에 사용하고 직접 손실에는 넣지 않는다.
외부 방법의 출처와 변경사항은 [SOURCES.json](SOURCES.json),
[DCCA 설명](dcca_fusion/README.md)에 있다.

## 실행 순서

저장소 루트에서 실행한다. 데이터셋, 사전학습 가중치, 임베딩 캐시와 기존 결과 폴더는
커밋에 포함되지 않는다. 기존 `feature_extractors/.venv` 또는 설명서에 명시한 패키지가
준비된 환경과 C++17 컴파일러가 필요하다. 실행 코드는 시스템 환경을 설치·변경하지 않는다.

얼굴–지문: MUCT 얼굴 캐시와 Dryad 지문 캐시를 준비한 뒤 실행한다.
캐시 준비 및 경로 옵션은 [Dryad 설명서](dryad/README.md)를 따른다.
아래 기본 suite는 표 외의 단일 모달리티·고정 변환 진단도 포함한다.

```bash
bash reproduce_basline/dryad/run_suite.sh --device cpu
bash reproduce_basline/dcca_fusion/run_suite.sh --device cpu
```

장문–장정맥: 먼저 [LaKNet 학습·캐시 생성](../scripts/palm_tau0/README.md)을 수행한다.
아래 예시의 경로는 본인 실행에서 생성된 폴더로 바꾼다. 완료된 DCCA 실행의 checkpoint,
등록 계획과 평가 결과를 외부 베이스라인에서 같은 조건으로 다시 읽어 비교한다.

```bash
bash feature_extractors/run.sh -m scripts.palm_tau0.run --archive '/path/to/multimodal pp and pv.zip' --device cuda
bash feature_extractors/run.sh -m reproduce_basline.palm_dcca.run --source-run /path/to/completed_palm_tau0_run
bash feature_extractors/run.sh -m reproduce_basline.palm_baselines.run --reference-run /path/to/completed_palm_dcca_run
```

`palm_unimodal/`과 `palm_dcca_controls/`는 외부 베이스라인이 재사용하는 참조 검증,
파라미터 집계, 통계·학습 소스 확인 모듈을 포함하므로 함께 보존했다. 이들의 추가
단일 모달리티 실험을 실행해야만 위 비교가 가능한 것은 아니다.
새 실행 결과는 `reproduce_basline/results/` 아래 별도 폴더에 저장한다.

## 결과 출처와 해석 범위

표를 집계한 로컬 실행 폴더는 다음과 같다. 폴더 자체는 Git에 포함하지 않는다.

- 얼굴–지문 외부: `results/dryad_20261130_110210_512337`, `best_recovery` 항목.
- 얼굴–지문 내부/제안: `results/dcca_20261130_143805_140902`, A_concat/B_concat_dcca.
- 장문–장정맥 내부/제안: `results/palm_dcca_20261130_172042_663419`.
- 장문–장정맥 외부 통합: `results/palm_baselines_20261201_093518_163414`.

장문–장정맥에서 제안 방법의 평균 복구율은 MDH-BLA보다 2.18%p 높지만 사람 단위
bootstrap 차이 구간은 -1.01~+5.17%p로 우위를 확정하지 못한다. 제안 방법의 타인 BCH
복구율은 0.0264%, 타인 장문+본인 장정맥 교체 복구율은 7.20%이다. 복구율만으로
보안을 주장하지 않는다. 전체 FE 키 추출과 암호학적 보안 강도를 평가한 실험도 아니다.
외부 모델과 제안 모델의 크기·하이퍼파라미터 탐색량은 동일하지 않다.

## 코드 검사

데이터나 기존 실행 결과 없이 가능한 합성 데이터 기반 검사:

```bash
bash feature_extractors/run.sh -m unittest reproduce_basline.test_baselines reproduce_basline.dryad.test_dryad reproduce_basline.dcca_fusion.test_experiment scripts.palm_tau0.test_protocol
```

기존 완료 실행과 캐시가 있는 로컬 환경에서는 장문 프로토콜, 참조 BCH 재현과 통계
검사도 실행한다. 이 통합 검사들의 기본 경로는 위 기존 실행 이름을 사용한다.

```bash
bash feature_extractors/run.sh -m unittest reproduce_basline.palm_dcca.test_protocol reproduce_basline.palm_unimodal.test_experiment reproduce_basline.palm_dcca_controls.test_experiment reproduce_basline.palm_baselines.test_experiment
```
