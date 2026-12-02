"""Summarize completed, frozen-test results without selecting a winning seed."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scripts.common.runtime import write_json, sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run_dir', type=Path)
    args = p.parse_args()
    directory = args.run_dir
    status = json.loads((directory/'status.json').read_text())
    if status['state'] != 'complete' or status['smoke']:
        raise ValueError('Need a completed full experiment, not a smoke run')
    with (directory/'comparison.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    primary = [row for row in rows if row['endpoint'] in ('best_recovery','fitted','fixed')]
    methods = list(dict.fromkeys(row['method'] for row in primary))
    metrics = ['genuine_HD','genuine_p95','genuine_exact_BCH','impostor_exact_BCH',
               'replaced_face_BCH','replaced_finger_BCH','genuine_wrong_candidate']
    summaries = {}
    for method in methods:
        members = [r for r in primary if r['method'] == method]
        summaries[method] = dict(runs=len(members), guard_passes=sum(r['guard_passed']=='True' for r in members),
            **{key: dict(mean=float(np.mean([float(r[key]) for r in members])),
                        std=float(np.std([float(r[key]) for r in members]))) for key in metrics})
    deltas = {}
    for method in ('mdh_fca','mdh_bla','gmu_mdh'):
        if method not in methods:
            continue
        for control in ('face_mdh','finger_mdh'):
            difference = []
            for row in primary:
                if row['method'] != method:
                    continue
                other = [r for r in primary if r['method']==control and
                         (r['seed'],r['pairing_seed'])==(row['seed'],row['pairing_seed'])]
                if other:
                    difference.append(float(row['genuine_exact_BCH'])-float(other[0]['genuine_exact_BCH']))
            if difference:
                deltas[method+' minus '+control] = dict(count=len(difference), mean_percentage_points=100*float(np.mean(difference)),
                    std_percentage_points=100*float(np.std(difference)), positive_runs=sum(v>0 for v in difference),
                    zero_runs=sum(v==0 for v in difference))
    value = dict(primary_endpoint='validation best_recovery with guards; fixed/fitted where applicable',
                 summaries=summaries, paired_differences=deltas,
                 comparison_sha256=sha256(directory/'comparison.csv'), analysis_source_sha256=sha256(__file__))
    write_json(directory/'analysis.json', value)
    lines = ['# 세 논문 계열 baseline 결과 분석', '',
        'MDH-FCA/BLA, GMU+MDH, ITQ를 공통512비트·BCH t=32 조건으로 비교했다.',
        '**MDHND의 NND까지 포함한 전체 재현은 아니다.** 원논문에서 바뀐 부분은 SOURCES.json을 참조한다.', '',
        '신경망은 검증 best_recovery 기준. 모든 대응3개×초기값3개 결과를 포함하며 시험 최고 seed를 선택하지 않았다.', '',
        '| 조건 | 실행 수 | 정상 평균 오류 | 실제 BCH 복구율 | 타인 복구율 | 얼굴만 타인으로 교체 | 지문만 타인으로 교체 | 검증 guard 통과 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for method, r in summaries.items():
        def fmt(key, rate=True):
            scale=100 if rate else 1
            return f"{scale*r[key]['mean']:.2f} ± {scale*r[key]['std']:.2f}"+('%' if rate else '')
        lines.append(f"| {method} | {r['runs']} | {fmt('genuine_HD',False)} | {fmt('genuine_exact_BCH')} | "
            f"{fmt('impostor_exact_BCH')} | {fmt('replaced_face_BCH')} | {fmt('replaced_finger_BCH')} | {r['guard_passes']}/{r['runs']} |")
    lines += ['', '## 동일 대응·초기값에서의 단일 모달리티 대비 차이', '',
              '| 비교 | 복구율 차이 평균 ± SD (%p) | 개선한 실행 수 |', '|---|---:|---:|']
    for label, r in deltas.items():
        lines.append(f"| {label} | {r['mean_percentage_points']:+.2f} ± {r['std_percentage_points']:.2f} | {r['positive_runs']}/{r['count']} |")
    lines += ['', '## 해석 범위', '',
        '- 정상 복구율과 타인·한쪽교체 복구율을 함께 읽어야 한다. 높은 정상 복구율만으로 두 모달리티의 필요성이 입증되지는 않는다.',
        '- 단일 모달리티 모델에서 사용하지 않는 모달리티를 바꾸면 정상 복구율이 유지되는 것이 정상적인 대조 결과다.',
        '- 실제시험30명, 각4회전. 반복회전과9개 대응/초기값 실행을 새로운270명 또는1080명으로 해석하지 않는다.',
        '- 임의 타인/교체 공격에 대한 관측0%는 적응형 공개helper 공격 안전성·128비트 보안 등의 증명이 아니다.',
        '- 직렬화된 sketch는80바이트지만 독립 제약 수와 동일하지 않다. 최종 FE/key extractor는 평가하지 않았다.',
        '- 기존MUCT+UareU 결과와 등록장수·사람·전처리 입력 도메인이 다르므로 직접 성능 향상 수치로 비교하지 않는다.',
        '- full MDHND 및 다른 데이터/센서에서의 검증은 이번 결과에 포함되지 않았다.',
        '- 이 결과로 새 아키텍처의 novelty를 주장하지 않는다. 같은 조건에서 제안 구조·손실·단일모달 대조를 추가해야 한다.']
    (directory/'analysis_ko.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(json.dumps(value,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
