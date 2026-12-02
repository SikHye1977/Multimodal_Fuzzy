"""Keep external methods separate from same-architecture internal ablations."""
from pathlib import Path

import numpy as np

from scripts.common.runtime import write_csv,write_json
from scripts.palm_tau0.metrics import masks
from reproduce_basline.palm_unimodal.reporting import cluster_delta


LABELS = dict(mdh_fca='MDH-FCA (외부)',mdh_bla='MDH-BLA (외부)',
    gmu_mdh='GMU+MDH (외부)',itq='PCA-ITQ (외부)',pca_sign='PCA-sign (보조)',
    A_concat='동일 구조 Concat (내부)',B_concat_dcca='제안 Concat+DCCA')


def paired_comparisons(rows,plan,bootstrap):
    labels = np.asarray(plan['labels'])
    people = [plan['users'][i]['person'] for i in labels]
    rng = np.random.default_rng(175903)
    draws = rng.integers(len(set(people)),size=(bootstrap,len(set(people))))
    outcomes = {}
    for row in rows:
        directory = Path(row['evaluation_dir'])
        with np.load(directory/'private_codes.npz',allow_pickle=False) as data:
            if not np.array_equal(data['labels'],labels):
                raise ValueError('Comparison query order differs')
        with np.load(directory/'distances.npz',allow_pickle=False) as data:
            hd,exact = data['hamming'],data['exact']
            if hd.shape!=(len(plan['users']),len(labels)) or hd.shape!=exact.shape:
                raise ValueError('Comparison matrix shapes differ')
            own,success = hd[labels,np.arange(len(labels))],exact[labels,np.arange(len(labels))]
            if not (np.isclose(own.mean(),row['genuine_hd']) and
                    np.isclose(success.mean(),row['genuine_exact_BCH']) and
                    np.isclose(exact[masks(plan)['impostor_different_person']].mean(),row['impostor_exact_BCH'])):
                raise ValueError('Stored outcomes disagree with aggregate metrics')
        group = outcomes.setdefault(row['condition'],{})
        if row['seed'] in group:
            raise ValueError('Duplicate condition/seed')
        group[row['seed']] = (own,success)
    result = []
    if 'B_concat_dcca' not in outcomes:
        return result
    for control in ('mdh_fca','mdh_bla','gmu_mdh','itq','A_concat'):
        if control not in outcomes:
            continue
        seeds = sorted(outcomes['B_concat_dcca'])
        if seeds!=sorted(outcomes[control]):
            raise ValueError('Comparison seed sets differ')
        a,b = [np.stack([outcomes[c][s][1] for s in seeds]) for c in ('B_concat_dcca',control)]
        result.append(dict(treatment='B_concat_dcca',control=control,
            recovery_rate_change=cluster_delta(a,b,people,draws),
            hamming_change=cluster_delta(
                np.stack([outcomes['B_concat_dcca'][s][0] for s in seeds]),
                np.stack([outcomes[control][s][0] for s in seeds]),people,draws),
            paired_success_counts=[dict(seed=s,queries=len(labels),rescued=int((a[i]&~b[i]).sum()),
                lost=int((~a[i]&b[i]).sum())) for i,s in enumerate(seeds)]))
    return result


def report(output,rows,paired,args,elapsed):
    write_json(output/'comparison.json',rows)
    write_csv(output/'comparison.csv',list(dict.fromkeys(k for r in rows for k in r)),rows)
    aggregate = {}
    fields = ('genuine_hd','genuine_exact_BCH','genuine_within32','impostor_hd','impostor_exact_BCH',
              'eer','variable_bits','constant_probe','replace_palmprint','replace_palmvein')
    for condition in LABELS:
        group = [r for r in rows if r['condition']==condition]
        if not group:
            continue
        aggregate[condition] = dict(runs=len(group),
            inference_parameters=group[0]['inference_parameters'],
            training_parameters=group[0]['training_parameters'],
            stored_linear_coefficients=group[0].get('stored_linear_coefficients',0),
            guard_passes=sum(r['validation_guard_passed'] for r in group),
            **{k:dict(mean=float(np.mean([r[k] for r in group])),std=float(np.std([r[k] for r in group]))) for k in fields})
    write_json(output/'aggregate.json',aggregate)
    write_json(output/'paired_changes.json',dict(comparisons=paired,
        note='Proposed minus comparator. Paired seeds averaged before person-cluster bootstrap; exploratory unadjusted intervals.'))
    lines = ['# 장문·장정맥 외부 베이스라인 비교'+(' — SMOKE ONLY' if args.smoke else ''),'',
        '고정 CompNet/LaKNet, 동일 사람 분할 TRAIN 58 / VAL 20 / TEST 20명. 같은 사람의 두 손은 같은 분할.',
        '등록 5장 unit embedding 평균→재정규화→모델, 질의는 겹치지 않는 1장. 512비트, τ=0, 실제 BCH t=32.',
        '외부 논문의 표현 생성 부분을 공통 조건에 맞춘 구현이며, 원논문 전체 시스템이나 원논문 성능의 재현이 아니다.',
        'MDH-FCA/BLA는 NND를 생략하고 기존 BCH로 통일한다. GMU는 MDH hash head를 추가한 변형이다.',
        f'Neural: seeds={args.seeds}, {args.epochs} epochs, Adam lr={args.lr}, weight decay=1e-5, clip=5, batch={args.batch_size} hands, rounds={args.train_rounds}.',
        '신경망은 같은 MDH 분류·양자화·표본 내부 균형 손실, beta 1→2→5→10과 동일 배치 순서/VAL 선택 기준을 사용한다.',
        'PCA/ITQ는 TRAIN만으로 적합한다. 8회 등록 계획에서 손별 등록 평균·질의 1개를 모아 1,856행을 구성한다.',
        f'PCA는 공통 512축, ITQ는 초기 회전 seed별 {args.itq_iterations}회 반복. 신원 분류 정답은 사용하지 않는다.',
        'PCA-sign은 회전 효과를 확인하는 결정적 보조 기준이며 한 번만 평가한다.',
        '학습형 epoch는 VAL guard→손별 ≤32 비율→오류→EER 순으로 선택한다. epoch 0은 제외한다.',
        'ITQ는 미리 정한 마지막 반복을 평가하고 VAL guard는 진단만 기록한다. 모든 선택을 잠근 후 TEST를 평가한다.',
        '모델 크기는 같지 않으며 표에 표시한다. 제안 모델은 기존 λ=.01/.1/1 탐색을 거쳤고 외부 모델에는 새 하이퍼파라미터 탐색을 하지 않았다.', '',
        '| 방법 | 추론 파라미터 | 평균 비트 오류 | BCH 복구율 | 타인 BCH 복구율 | VAL 기준 통과 |',
        '|---|---:|---:|---:|---:|---:|']
    for name,s in aggregate.items():
        g,r,i = [s[k] for k in ('genuine_hd','genuine_exact_BCH','impostor_exact_BCH')]
        params = f"{s['inference_parameters']:,}" if not s['stored_linear_coefficients'] else '선형 계수 별도'
        lines.append(f"| {LABELS[name]} | {params} | {g['mean']:.2f} ± {g['std']:.2f} | "
                     f"{100*r['mean']:.2f}% ± {100*r['std']:.2f}%p | {100*i['mean']:.4f}% | {s['guard_passes']}/{s['runs']} |")
    lines += ['', '±는 같은 인물 분할의 초기화 간 표준편차이며, 새로운 인물 분할의 반복이 아니다. guard 실패는 숨기지 않는다.',
        '선형 모델은 nn.Parameter가 0개지만 평균/PCA/회전 계수가 저장된다. 신경망보다 모델이 없다는 뜻이 아니다.', '',
        '| 방법 | 타인 평균 HD | 다른 사람 장문 + 본인 장정맥 복구 | 본인 장문 + 다른 사람 장정맥 복구 |',
        '|---|---:|---:|---:|']
    for name,s in aggregate.items():
        lines.append(f"| {LABELS[name]} | {s['impostor_hd']['mean']:.2f} | "
                     f"{100*s['replace_palmprint']['mean']:.2f}% | {100*s['replace_palmvein']['mean']:.2f}% |")
    lines += ['', '교체 평가는 기존 융합 실험과 같은 RNG=1851의 질의별 타인 한 명 교체다. 최적화된 공격이나 전체 타인 조합이 아니다.', '',
        '| 제안 모델 − 비교 모델 | BCH 차이 (%p) | 사람 단위 bootstrap 95% 구간 |',
        '|---|---:|---:|']
    for p in paired:
        d = p['recovery_rate_change']; lo,hi = d['person_bootstrap95']
        lines.append(f"| Concat+DCCA − {LABELS[p['control']]} | {100*d['mean']:+.2f} | [{100*lo:+.2f}, {100*hi:+.2f}] |")
    if args.smoke:
        lines += ['', 'SMOKE 동작 검사이며 본 융합 결과를 합치지 않았다. 성능 결론에 사용하지 않는다.']
    lines += ['', 'TEST: 40개 손, 정상 199쌍, 다른 사람 7,562쌍, 같은 사람 반대 손 199쌍/seed.',
        'BCH에는 질의 비트와 sketch만 전달하고 등록 비트는 정답 비교에만 사용한다. 전체 FE/key extractor 및 보안 강도 검증은 아니다.',
        '비트 균형/상수 추측 검사는 엔트로피 또는 공개 보조정보 공격 안전성을 증명하지 않는다.',
        '시험 인물을 반복 사용한 탐색적 결과이다. 신뢰구간은 다중비교 보정을 하지 않았다.',
        '이미 수행한 모델 선택·기존 융합 가중치·원본 데이터는 변경하지 않는다. CompNet 사전학습 인물 중복은 독립적으로 확인되지 않았다.',
        f'기존 비교 결과: {args.reference_run}', f'실행 시간: {elapsed:.1f}초.', '']
    (output/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
