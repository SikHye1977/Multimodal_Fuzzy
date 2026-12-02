# 세 논문 계열 비교: MUCT + Dryad / BCH t=32

새 지문 데이터에서 표현 생성 방식을 비교하는 실험이다. 과거 U.are.U 결과와 분할·등록 장수·참여자가 다르므로 수치를 직접 비교하지 않는다.

## 비교 범위

| 논문 | 실행 이름 | 구조 / 유지한 요소 |
|---|---|---|
| [Learning to Authenticate with Deep Multibiometric Hashing and Neural Network Decoding (ICC 2019)](https://arxiv.org/abs/1902.04149) | `mdh_fca`, `mdh_bla` | FCA: 각512→1024 ReLU→연결2048→FC512 ReLU→hash512. BLA: 각512→64 ReLU→외적4096→FC512 ReLU→hash512. |
| [Gated Multimodal Units for Information Fusion (2017)](https://arxiv.org/abs/1702.01992) | `gmu_mdh` | 각512→64 tanh; 입력 연결1024→64 sigmoid gate; 좌표별 가중합→FC512 ReLU→hash512. |
| [Iterative Quantization (CVPR 2011)](https://slazebni.cs.illinois.edu/publications/cvpr11_small_code.pdf) | `itq` | 연결1024→TRAIN 평균 제거/PCA512→학습 직교회전512→sign. |

원논문 전체 시스템 재현이 아닌 **공통 BCH 조건으로 수정한 표현 생성부 비교**다.
첫 번째는 **MDH-FCA/BLA + BCH**로 표기한다. MDHND의 NND와 pseudo-codeword 정답 생성은 포함하지 않는다.
GMU는 원래 영화 장르 분류 논문이며, 여기서는 GMU에 MDH 해싱/손실과 BCH를 추가했다.
ITQ도 생체 키 복구 전용 방법이 아니다. 유지/변경 사항은 `SOURCES.json`에 명시했다.
`Deep Hashing for Secure Multimodal Biometrics`는 MDH와 표현 구조가 중복되고 보호 체계가 달라 별도 세 번째 방법으로 중복 집계하지 않는다.

대조군은 학습한 `face_mdh`, `finger_mdh`, `pca_sign`, `raw_face`, `raw_finger`, `random_projection`이다.
단독 학습 모델은 512→1024 ReLU→512 ReLU→512이고 학습 손실·예산·선택 조건은 융합 모델과 같다.
파라미터 수까지 같게 만든 비교는 아니며 각 실행에 개수를 기록한다.

## 데이터와 분할

- 얼굴: 기존 자동 SCRFD 정렬 + 고정 ArcFace-IResNet50의 원본 MUCT 3,755장/276명 캐시.
- 지문 원본 선택: Dryad 2D의 **150명 각각 오른손 검지(ID2) 4장**, 총600장. 손가락 선택은 특징/성능을 보기 전에 고정했다.
- 픽셀 해시 검사에서 참여자6의 촬영1=3, 촬영2=4인 중복을 발견했다. 독립적인3+1 구성이 불가능하여 이 참여자를 통째로 제외한다. 최종 사용은 **149명·596장**이며 원본/캐시는 삭제하지 않는다. 파일명만 다른 같은 이미지를 등록·질의에 나누지 않는다.
- 고정 DeepPrint TexMinu512, 기존 palette-aware grayscale→흰색 square pad→299×299→Gabor(ridge_width3.8) 전처리를 사용한다. Dryad에 맞춘 검출/정렬·ridge-width 튜닝은 하지 않았다.
- `2D_Database.7z`의 6,000개 이미지 목록을 검증하고 위600장만 별도 캐시 폴더에 푼다. `.bmp`와 `.BMP`를 모두 처리한다. 원본 압축파일을 변경하지 않는다.
- 얼굴276명 중149명을 사용해 지문149명과 **가상** 일대일 대응한다. 실제 동일인의 얼굴·지문이 아니다.
- 원래 split seed2026의90/30/30 분할에서 중복 참여자6은 학습에만 속했다. 학습 지문1명과 고정된 학습 얼굴 목록의 마지막1명을 제거하여 **89명 학습 / 30명 검증 / 30명 시험**으로 정정했다. 대응 seed17/29/43은 각 분할 내부 대응만 바꾸며 검증·시험 참여자는 바뀌지 않는다.
- 127명의 미배정 얼굴과 나머지 Dryad 손가락/3D 파일은 이번 실험에 사용하지 않는다.
- 각 모달리티 등록3장 산술평균(재정규화 없음), 질의1장. 등록·질의 forward는 독립적이다.
- 검증/시험: 얼굴 등록3장은 고정하고 서로 다른 질의 얼굴4장을 사용한다. 지문은 1~4번을 각각 질의로, 나머지3장을 등록으로 사용하는 **4개 회전**이다. 회전마다 별도로 등록/sketch를 생성한다.
- 검증/시험 각각120개 genuine 시도, 3,480개 서로 다른 사람의 impostor 쌍. 이는 실제120명이 아니라 **30명이 반복 측정된 것**이다.
- 학습에서는 매 epoch 등록 얼굴을 다시 뽑고, 지문 질의 촬영은 순환한다. 동일 쌍 안에는 등록·질의 중복이 없다. epoch 사이의 재사용은 학습 데이터 내부 증례 구성이다.

## 학습과 평가

신경망5조건 × 초기값 seed3개 × 가상 대응3개 = **45회 학습**, 각100epoch.
Adam lr0.001, weight_decay1e-5, 배치32신원, epoch당4회 identity-balanced sampling.
배치에는 각 신원의 등록 평균과 질의가 함께 들어간다. 신원 ID는 분류 정답에만 쓰고 모델 입력에 넣지 않는다.
전역 입력 배율sqrt(512); `o=tanh(beta*raw)`, beta=1→2→5→10을 동일 epoch구간에 적용한다.

```text
loss = mean CE(classifier(o), identity)
       + 0.01 [-sum(o²)/512]
       + 0.01 [sum_samples(mean_bits(o)²)]
```

마지막 항은 논문 식의 **표본 내부 비트 균형**이지 비트 간 독립성/모집단 엔트로피 보장이 아니다.
이번 baseline에는 새 ≤32 반경 손실·타인 margin 손실을 넣지 않는다.
ITQ는 TRAIN만으로8개 등록/질의 구성, 총1,424행을 만들고 PCA 및50회 직교회전을 추정한다. 검증/시험을 적합에 쓰지 않는다.

- 출력 실수의 **0 이상을1**로 만들어512비트. 등록별 tau/등록 embedding을 질의 입력으로 전달하거나 공개 저장하지 않는다.
- 기존 `BCH/BCH.cpp` 사용: GF(2^10), 단축길이512, **t=32 고정**.
- 주 체크포인트는 검증 `≤32`가 최대인 `best_recovery`; 보조는 검증 EER 최소 `best_eer`.
- 두 선택에서 타인≤32≤0.1%, 타인 평균거리≥96, 가변좌표≥256, 상수추측≤32≤1%를 우선 충족해야 한다. 만족 모델이 없으면 실패 진단을 남기며 유효한 고성능 모델로 취급하지 않는다.
- epoch0은 초기값 진단만 남긴다. **모든 대응·초기값의 선택을 끝내고 체크포인트 해시를 고정한 후 TEST**를 평가한다. 시험 최고 seed를 고르지 않는다.
- 정상 해밍 평균/P95/≤32, 실제 BCH 등록512비트 완전 일치, 타인 복구, 잘못된 후보 반환, 모든 타인에 대한 한쪽 모달리티 교체, 누락, 상수 추측을 기록한다.
- 시험30명 중 한쪽만 타인의 입력으로 바꾸는 모든 대안(회전별870개, 총3,480개/교체유형)을 평가한다.
- 사람 단위 bootstrap CI를 개별 실행에 저장한다. 회전/초기값/대응은 서로 독립 참여자가 아니며, 집계 SD도 일반화 신뢰구간이 아니다.
- sketch 직렬화80바이트=640비트는 **저장 크기**이며 공개되는 독립 제약 수나 보안 강도가 아니다. 최종 FE/key extractor는 구현하지 않았다.
- 타인/교체 공격0%도 공개 모델+helper를 이용한 적응형 공격의 안전성이나 암호학적 보안을 증명하지 않는다.
- MUCT는 이전 프로젝트에서 반복 분석했으므로 이번 결과도 탐색적이다. Dryad 전처리의 적합성은 별도 점검 대상이다.

## 실행

기존 환경을 그대로 사용한다. 드라이버나 패키지를 설치하지 않는다.

```bash
cd /home/uxm2/hsh/2026_2/multimodal_biometric

# 600장 추출 및 고정 DeepPrint 캐시 생성; 중간 chunk 재사용 가능
bash feature_extractors/run.sh -u -m reproduce_basline.dryad.prepare --device cpu

# 읽기 전용 데이터/분할 검사
bash reproduce_basline/dryad/run_suite.sh --check-only --device cpu

# 전체 비교: 45회 신경망 학습, ITQ9회 및 대조군
bash reproduce_basline/dryad/run_suite.sh --device cpu

# 짧은 실행경로 점검; 논문 성능 수치로 사용 금지
bash reproduce_basline/dryad/run_suite.sh --smoke --device cpu

# 한 대응·초기값만 실행하는 선택지
bash reproduce_basline/dryad/run_suite.sh --device cpu --pairing-seeds 17 --seeds 17

bash feature_extractors/run.sh -m unittest reproduce_basline.dryad.test_dryad -v

# 완료한 전체 실행 분석; 실제 출력 폴더를 지정
bash feature_extractors/run.sh -m reproduce_basline.dryad.analyze reproduce_basline/results/dryad_<시각>
```

GPU가 정상 사용 가능하면 `--device cuda`를 사용한다. 사용할 수 없을 때 명시한 cuda를 CPU로 몰래 바꾸지 않는다.
현재 장비에서 NVML driver/library version mismatch가 확인되어 최초 실행은 CPU다.
진행률·경과시간·단계 ETA·남은 신경망 학습시간을 출력한다. 후자의 추정에는 ITQ/BCH 후처리가 포함되지 않는다.
학습 중간 재개는 지원하지 않는다. 중단된 실행은 status/로그를 확인한 뒤 새 결과 디렉토리에서 재실행한다.

결과: `reproduce_basline/results/dryad_<시각>/` (`SMOKE_dryad_...`와 구분)

- `summary.md`, `aggregate.csv`: 방법/체크포인트별 평균±SD.
- `aggregate_by_pairing.csv`, `comparison.csv`: 대응별 집계/모든 개별 실행.
- `status.json`, `progress.log`: 진행·완료 상태.
- `config.json`, `source/`, `selection_complete.json`: 소스/입력/선택 checkpoint 해시 및 설정.
- `pairing*/participants.json`, `splits.json`, `*_protocol.json`: 실제 분할·가상 대응·등록/질의 인덱스.
- `pairing*/*/history.csv`: 학습/검증 추이; 초기/최종/선택 모델은 별도.
- `evaluation/**/metrics.json`: 실제BCH와 모든교체 결과; `rotation*`: 회전별 세부 결과.
- `public_sketch.npz`: sketch만. `codes_private.npz` 등은 비공개 연구 평가자료로, 공개 배포하지 않는다.
- 원본/추출 이미지/임베딩/체크포인트/결과는 Git 제외 상태를 유지한다.

첫 예비 실행 `dryad_20261130_105404_507455`는 중복을 발견하여 시험평가 전에 중단했고 무효 표시했다. 이 실행과 중복 제외 전 smoke 수치는 연구 결과로 사용하지 않는다.
