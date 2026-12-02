"""Pre-specified input-information and DCCA-effect comparisons on paired queries."""
from pathlib import Path

import numpy as np

from scripts.common.runtime import write_csv, write_json
from scripts.palm_tau0.metrics import masks
from reproduce_basline.palm_unimodal.reporting import cluster_delta


LABELS = {
    'A_concat': '장문+장정맥 / DCCA 없음',
    'B_concat_dcca': '장문+장정맥 / DCCA (기존 VAL 선택)',
    'pv_zero': '장정맥+장정맥 / DCCA 없음',
    'pv_fixed': '장정맥+장정맥 / 동일 λ',
    'pv_tuned': '장정맥+장정맥 / VAL 선택 λ',
    'pp_zero': '장문+장문 / DCCA 없음',
    'pp_fixed': '장문+장문 / 동일 λ',
    'pp_tuned': '장문+장문 / VAL 선택 λ',
}


def comparison_pairs(conditions):
    pairs = [('B_concat_dcca', 'A_concat', 'fusion_dcca_effect')]
    for modality in ('pv', 'pp'):
        pairs.append(('A_concat', f'{modality}_zero', 'input_information_without_dcca'))
        for kind in ('fixed', 'tuned'):
            control = f'{modality}_{kind}'
            pairs.append(('B_concat_dcca', control, 'input_information_' + kind))
            pairs.append((control, f'{modality}_zero', 'same_modality_dcca_effect_' + kind))
    return [(a,b,purpose) for a,b,purpose in pairs if a in conditions and b in conditions]


def comparisons(rows, plan, bootstrap):
    labels = np.asarray(plan['labels'])
    people = [plan['users'][label]['person'] for label in labels]
    rng = np.random.default_rng(175903)
    draws = rng.integers(len(set(people)), size=(bootstrap, len(set(people))))
    outcomes = {}
    for row in rows:
        path = Path(row['evaluation_dir'])
        with np.load(path/'private_codes.npz', allow_pickle=False) as data:
            if not np.array_equal(data['labels'], labels):
                raise ValueError('Unmatched query labels')
        with np.load(path/'distances.npz', allow_pickle=False) as data:
            hd, exact = data['hamming'], data['exact']
            if hd.shape != (len(plan['users']),len(labels)) or exact.shape != hd.shape:
                raise ValueError('Unmatched enrolled/query matrix dimensions')
            own = hd[labels,np.arange(len(labels))]
            recovered = exact[labels,np.arange(len(labels))].astype(bool)
            impostor = exact[masks(plan)['impostor_different_person']]
            if not (np.isclose(own.mean(),row['genuine_hd']) and
                    np.isclose(recovered.mean(),row['genuine_exact_BCH']) and
                    np.isclose(impostor.mean(),row['impostor_exact_BCH'])):
                raise ValueError('Stored outcomes disagree with reported metrics')
        group = outcomes.setdefault(row['condition'], {})
        if row['seed'] in group:
            raise ValueError('Duplicate condition/seed endpoint')
        group[row['seed']] = (own, recovered)
    result = []
    for treatment, control, purpose in comparison_pairs(outcomes):
        seeds = sorted(outcomes[treatment])
        if seeds != sorted(outcomes[control]):
            raise ValueError('Comparison seed sets differ')
        a = np.stack([outcomes[treatment][seed][1] for seed in seeds])
        b = np.stack([outcomes[control][seed][1] for seed in seeds])
        result.append(dict(treatment=treatment, control=control, purpose=purpose,
            direction='treatment minus control',
            recovery_rate_change=cluster_delta(a,b,people,draws),
            hamming_change=cluster_delta(
                np.stack([outcomes[treatment][seed][0] for seed in seeds]),
                np.stack([outcomes[control][seed][0] for seed in seeds]), people,draws),
            impostor_rate_change=float(
                np.mean([r['impostor_exact_BCH'] for r in rows if r['condition']==treatment]) -
                np.mean([r['impostor_exact_BCH'] for r in rows if r['condition']==control])),
            paired_success_counts=[dict(seed=seed, queries=len(labels),
                rescued=int((a[i]&~b[i]).sum()), lost=int((~a[i]&b[i]).sum()),
                both_success=int((a[i]&b[i]).sum()), both_failure=int((~a[i]&~b[i]).sum()))
                for i,seed in enumerate(seeds)]))
    return result


def write_report(output, rows, paired, args, elapsed):
    write_json(output/'comparison.json', rows)
    # Reference and new records have different metadata: preserve the union.
    columns = list(dict.fromkeys(key for row in rows for key in row))
    write_csv(output/'comparison.csv', columns, rows)
    aggregate = {}
    fields = ('genuine_hd','genuine_within32','genuine_exact_BCH','impostor_hd',
              'impostor_exact_BCH','eer','variable_bits','constant_probe')
    for condition in LABELS:
        group = [r for r in rows if r['condition']==condition]
        if group:
            aggregate[condition] = dict(runs=len(group),
                cca_weights=sorted({r['cca_weight'] for r in group}),
                training_parameters=group[0]['training_parameters'],
                inference_parameters=group[0]['inference_parameters'],
                validation_guard_passes=sum(r['validation_guard_passed'] for r in group),
                **{field:dict(mean=float(np.mean([r[field] for r in group])),
                              std=float(np.std([r[field] for r in group]))) for field in fields})
    write_json(output/'aggregate.json', aggregate)
    write_json(output/'paired_changes.json', dict(comparisons=paired,
        note='Average paired seeds first, then bootstrap TEST people. Exploratory, unadjusted intervals; reused TEST split.'))
    lines = ['# 같은 모달리티 DCCA 대조 실험' + (' — SMOKE ONLY' if args.smoke else ''), '',
        '목적: Concat+DCCA의 추가 이득이 두 모달리티의 정보인지, 동일 모달리티에서도 얻는 DCCA 학습 효과인지 비교한다.',
        'CompNet·LaKNet 고정. 사람 분할 58/20/20 유지. 등록 5장 평균 후 정규화, 질의 1장. 512비트, τ=0, BCH t=32.',
        '모든 조건은 독립 분기 512→128(GELU)→32 두 개 → Concat 64 → 512(ReLU) → 512로 동일하다.',
        '장정맥+장정맥 및 장문+장문은 같은 임베딩을 두 분기에 넣는다. 촬영본을 추가하거나 서로 다른 두 장을 넣지 않는다.',
        f'Seeds {args.seeds}; {args.epochs} epochs; Adam lr={args.lr}; batch={args.batch_size} hands; rounds={args.train_rounds}.',
        f'DCCA λ 탐색: {args.cca_weights}. 기존 융합의 VAL 선택 λ={args.fixed_weight:g}를 동일 λ 비교에 사용한다.',
        'MDH 분류·양자화·균형 손실 및 DCCA의 ridge=.001, 32개 성분을 기존 코드 그대로 사용한다.',
        '동일 λ 비교는 손실의 가중치까지 맞춘 입력 대조이며, VAL 선택 λ 비교는 각 입력 조건에 같은 탐색 예산을 준 비교이다.',
        'λ=0도 새로 학습하여 같은 모달리티에서 DCCA 추가 효과를 직접 비교한다. λ는 시드별이 아니라 모달리티별로 VAL 평균에서 하나를 선택한다.',
        '모든 epoch/λ 선택은 VAL에서 완료한 뒤 잠그고 TEST를 평가한다. epoch 0은 진단만 한다.', '',
        '| 조건 | λ | 평균 비트 오류 | BCH 복구율 | 타인 평균 거리 | 타인 BCH 복구율 | VAL 기준 통과 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for condition, stats in aggregate.items():
        h,r,i,d = [stats[key] for key in ('genuine_hd','genuine_exact_BCH','impostor_exact_BCH','impostor_hd')]
        weights = ', '.join(f'{w:g}' for w in stats['cca_weights'])
        lines.append(f"| {LABELS[condition]} | {weights} | {h['mean']:.2f} ± {h['std']:.2f} | "
                     f"{100*r['mean']:.2f}% ± {100*r['std']:.2f}%p | {d['mean']:.2f} | "
                     f"{100*i['mean']:.4f}% | {stats['validation_guard_passes']}/{stats['runs']} |")
    lines += ['', '±는 같은 인물 분할에서 초기화 시드 간 표준편차이다. 독립적인 시험 인물 반복이 아니다.',
        '동일 λ와 VAL 선택 λ가 같으면 같은 체크포인트를 재사용한 두 비교이며, 독립된 두 번의 실험으로 세면 안 된다.',
        'VAL 기준을 통과하지 못한 모델도 숨기지 않고 표시한다. 높은 복구율만으로 성공이라고 판단하지 않는다.', '']
    if args.smoke:
        lines += ['SMOKE는 2 epochs 동작 검사이다. 기존 100-epoch 융합 결과는 합치지 않으며 성능 결론에 사용하면 안 된다.', '']
    lines += ['| 비교: 앞 조건 − 뒤 조건 | BCH 복구율 차이 | 사람 단위 95% 구간 | 타인 복구율 차이 |',
              '|---|---:|---:|---:|']
    for value in paired:
        rate = value['recovery_rate_change']
        low,high = rate['person_bootstrap95']
        lines.append(f"| {LABELS[value['treatment']]} − {LABELS[value['control']]} | "
                     f"{100*rate['mean']:+.2f}%p | [{100*low:+.2f}, {100*high:+.2f}]%p | "
                     f"{100*value['impostor_rate_change']:+.4f}%p |")
    lines += ['', '판단 순서:',
        '1. 장문+장정맥이 장정맥+장정맥 및 장문+장문보다 높은 복구율을 유지하는지 본다. 동일 λ와 동일 탐색 예산 비교를 모두 보고한다.',
        '2. 동일 모달리티 DCCA도 같은 수준에 도달하면, 기존 이득은 두 모달리티의 필요성보다 학습 손실 효과로 설명될 수 있다.',
        '3. 타인 복구율·거리·비트 다양성이 악화되는지 함께 본다. 제한된 타인 비교 성공률은 공개 보조정보 공격의 보안 증명이 아니다.',
        '4. 같은 입력을 투영한 두 분기의 높은 상관은 생체 모달리티 사이의 상관을 뜻하지 않는다. 상관 수치만으로 승자를 고르지 않는다.',
        '등록 비트는 복원 이후 정확 일치 평가에만 사용한다. 전체 FE 비밀 키 복구 실험은 아니다.',
        '같은 시험 인물에 대한 후속 탐색이며, 구간은 다중 비교 보정을 하지 않았다. 독립 데이터에서의 확증은 별도 과제이다.',
        '같은 사람의 양손은 같은 분할에 둔다. CompNet 외부 사전학습 인물 중복은 독립적으로 확인되지 않았다.',
        'paired_changes.json에는 각 비교에서 기존 실패를 복구한 건수와 기존 성공을 잃은 건수도 시드별로 기록한다.',
        f'기존 융합 결과: {args.reference_run}', f'실행 시간: {elapsed:.1f}초.', '']
    (output/'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
