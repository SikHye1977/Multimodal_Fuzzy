"""Compare fixed reference models without choosing a winner on TEST."""
from pathlib import Path

import numpy as np

from scripts.common.runtime import write_json, write_csv
from scripts.palm_tau0.metrics import masks


LABELS = dict(pp_single='장문 단독', pv_single='장정맥 단독',
    pp_concat_control='장문만: Concat 구조', pv_concat_control='장정맥만: Concat 구조',
    pp_gated_control='장문만: Gated 구조', pv_gated_control='장정맥만: Gated 구조',
    A_concat='장문+장정맥 Concat', B_concat_dcca='장문+장정맥 Concat+DCCA',
    C_gated='장문+장정맥 Gated', D_gated_dcca='장문+장정맥 Gated+DCCA')


def cluster_delta(treatment, control, query_people, draws):
    """Average paired seeds, then bootstrap people, not individual captures."""
    if treatment.shape != control.shape or treatment.ndim != 2 or treatment.shape[1] != len(query_people):
        raise ValueError('Need paired [seed,query] outcomes on the same query rows')
    delta = (treatment.astype(float)-control.astype(float)).mean(0)
    people = sorted(set(query_people))
    groups = [np.flatnonzero(np.asarray(query_people) == person) for person in people]
    samples = [float(delta[np.concatenate([groups[i] for i in draw])].mean()) for draw in draws]
    return dict(mean=float(delta.mean()), person_bootstrap95=np.quantile(samples,[.025,.975]).tolist(),
                seeds=treatment.shape[0], people=len(people), queries=len(query_people))


def paired_comparisons(rows, plan, bootstrap=1000):
    labels = np.asarray(plan['labels'])
    people = [plan['users'][i]['person'] for i in labels]
    rng = np.random.default_rng(175903)
    draws = rng.integers(len(set(people)), size=(bootstrap, len(set(people))))
    outcomes = {}
    for row in rows:
        dest = Path(row['evaluation_dir'])
        with np.load(dest/'private_codes.npz', allow_pickle=False) as n:
            if not np.array_equal(n['labels'], labels):
                raise ValueError('Reference/new query labels are not aligned')
        with np.load(dest/'distances.npz', allow_pickle=False) as n:
            hd, exact = n['hamming'], n['exact']
            if hd.shape != (len(plan['users']),len(labels)) or exact.shape != hd.shape:
                raise ValueError('Unmatched evaluation matrix shape')
            g = hd[labels,np.arange(len(labels))]
            recovered = exact[labels,np.arange(len(labels))]
            impostor = exact[masks(plan)['impostor_different_person']]
            if not (np.isclose(g.mean(),row['genuine_hd']) and
                    np.isclose(recovered.mean(),row['genuine_exact_BCH']) and
                    np.isclose(impostor.mean(),row['impostor_exact_BCH'])):
                raise ValueError('Saved per-query outcomes disagree with comparison summary')
        outcomes.setdefault(row['condition'], {})[row['seed']] = (g, recovered)
    output = []
    for fusion in ('A_concat','B_concat_dcca','C_gated','D_gated_dcca'):
        if fusion not in outcomes:
            continue
        arch = 'concat' if 'concat' in fusion else 'gated'
        for control in ('pp_single','pv_single',f'pp_{arch}_control',f'pv_{arch}_control'):
            if control not in outcomes:
                continue
            seeds = sorted(outcomes[fusion])
            if seeds != sorted(outcomes[control]):
                raise ValueError('Cannot compare different seed sets')
            item = dict(fusion=fusion, control=control, direction='fusion minus single-modality control')
            for field,index in (('hamming_change',0), ('recovery_rate_change',1)):
                a = np.stack([outcomes[fusion][s][index] for s in seeds])
                b = np.stack([outcomes[control][s][index] for s in seeds])
                item[field] = cluster_delta(a,b,people,draws)
            item['impostor_rate_change'] = float(
                np.mean([r['impostor_exact_BCH'] for r in rows if r['condition']==fusion]) -
                np.mean([r['impostor_exact_BCH'] for r in rows if r['condition']==control]))
            output.append(item)
    return output


def write_report(output, rows, paired, args, elapsed):
    write_json(output/'comparison.json', rows)
    write_csv(output/'comparison.csv', list(rows[0]), rows)
    aggregated = {}
    fields = ('genuine_hd','genuine_within32','genuine_exact_BCH','impostor_hd','impostor_exact_BCH',
              'eer','variable_bits','constant_probe')
    for condition in LABELS:
        group = [r for r in rows if r['condition']==condition]
        if not group:
            continue
        aggregated[condition] = dict(runs=len(group),
            training_parameters=group[0]['training_parameters'], inference_parameters=group[0]['inference_parameters'],
            validation_guard_passes=sum(r['validation_guard_passed'] for r in group),
            **{k:dict(mean=float(np.mean([r[k] for r in group])),std=float(np.std([r[k] for r in group]))) for k in fields})
    write_json(output/'aggregate.json', aggregated)
    write_json(output/'paired_changes.json', dict(comparisons=paired,
        note='Exploratory person-cluster bootstrap; average matched seeds first. Reused TEST people, not independent new validation. No TEST-based model selection.'))
    lines = ['# 학습형 단일모달 Hashing Head 비교'+(' — SMOKE ONLY' if args.smoke else ''), '',
        f'고정 CompNet·LaKNet / 사람 분할 58·20·20 / 등록 5장 평균·질의 1장 / 512비트 / τ=0 / BCH t=32.',
        f'신규 조건: {args.conditions}. Seeds {args.seeds}, {args.epochs} epochs, batch {args.batch_size} hands, {args.train_rounds} rounds/epoch.',
        '단일 분기: 512→128(GELU)→32→512(ReLU)→512. 파라미터 수 대조군: 기존 Concat/Gated의 두 분기에 동일한 한 모달리티만 입력한다.',
        '모두 동일한 MDH 분류·양자화·균형 손실과 검증 선택 기준을 사용한다. 단일모달에는 DCCA 손실이 없다. ID는 학습 정답이며 forward 입력이 아니다.',
        '새 모델의 모든 체크포인트를 검증 데이터로 확정한 후 시험한다. 기존 융합 모델의 선택·가중치·시험 결과는 변경하지 않는다.', '',
        '| 조건 | 추론 파라미터 | 동일 손 평균 오류 | 실제 BCH 복구율 | 타인 BCH 복구율 | VAL 기준 통과 |',
        '|---|---:|---:|---:|---:|---:|']
    for condition,s in aggregated.items():
        g,r,i = s['genuine_hd'],s['genuine_exact_BCH'],s['impostor_exact_BCH']
        lines.append(f"| {LABELS[condition]} | {s['inference_parameters']:,} | {g['mean']:.2f} ± {g['std']:.2f} | "
                     f"{100*r['mean']:.2f}% ± {100*r['std']:.2f}%p | {100*i['mean']:.4f}% | {s['validation_guard_passes']}/{s['runs']} |")
    lines += ['', '±는 같은 분할의 모델 초기화 간 표준편차다. 인물 분할을 반복한 결과가 아니다. 기준 실패 모델의 높은 복구율은 성공으로 해석하지 않는다.', '']
    if args.smoke:
        lines += ['이 실행은 파이프라인 동작 검증이며 성능 결론에 사용하면 안 된다. 짧게 학습한 모델을 100-epoch 융합 결과와 비교하지 않았다.', '']
    else:
        lines += ['| 융합 모델 | 비교 단일모달 | BCH 복구율 차이 (%p) | 사람 단위 bootstrap 95% 구간 | 타인 수락 차이 (%p) |',
                  '|---|---|---:|---:|---:|']
        for p in paired:
            r = p['recovery_rate_change']; lo,hi = r['person_bootstrap95']
            lines.append(f"| {LABELS[p['fusion']]} | {LABELS[p['control']]} | {100*r['mean']:+.2f} | "
                         f"[{100*lo:+.2f}, {100*hi:+.2f}] | {100*p['impostor_rate_change']:+.4f} |")
        lines += ['', '차이는 융합−단일모달이다. 사전에 정한 비교를 모두 표시하며, 시험에서 가장 유리한 단일모달만 고르지 않는다.',
            '같은 구조의 단일모달 대조군까지 넘어서는지, 타인 수락/비트 붕괴가 늘지 않는지 함께 판단한다.',
            'DCCA 효과 자체는 기존 A↔B, C↔D 비교로 분리한다. 동일 입력 대조군에는 DCCA를 넣지 않았으므로 DCCA 조건과는 입력 정보와 손실 두 항목이 다르다.',
            '시험 집단을 이전 분석에서 이미 관찰했으므로 이 비교는 탐색적이다. 최종 논문 주장은 새로운 사람 분할/데이터에서 확인해야 한다.', '']
    lines += ['BCH는 질의 비트와 공개 sketch만 받아 복원한다. 등록 비트는 복원 이후 정확 일치 평가에만 사용한다. 전체 FE/보안 강도 검증이 아니다.',
        '부정 비교는 다른 사람의 손, 같은 사람의 반대 손은 별도 집계. 학습·검증·시험에 같은 사람의 손이 겹치지 않는다.',
        '단일모달 모델이 사용하지 않는 모달리티를 교체하는 것은 유효한 공격 비교가 아니므로 교체 지표를 융합 결과와 직접 비교하지 않는다.',
        f'기존 융합 결과: {args.reference_run}', f'실행 시간: {elapsed:.1f}초.', '']
    (output/'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
