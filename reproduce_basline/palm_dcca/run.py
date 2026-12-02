"""Run the previous four DCCA conditions with frozen, truly paired palm inputs."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from scripts.common.paths import ROOT
from scripts.common.runtime import sha256,write_json,write_csv
from scripts.palm_tau0.data import enrollment_plan
from scripts.palm_tau0.metrics import masks
from reproduce_basline.protocol import identity_batches
from reproduce_basline.evaluation import infer,selection
from reproduce_basline.run import save,restore
from reproduce_basline.bch import BCHSketch
from reproduce_basline.dcca_fusion.models import DCCAFusionHash,ModelConfig,objective
from reproduce_basline.dcca_fusion.run import Reporter,select_global_weights,condition_name
from .protocol import Data,bank,metrics,distances
from .diagnostics import audit,linear_reference


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-run',type=Path,default=ROOT/'feature_extractors/results/palm_tau0_20261130_162649')
    p.add_argument('--output-dir',type=Path,default=ROOT/'reproduce_basline/results')
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--seeds',type=int,nargs='+',default=[17,29,43])
    p.add_argument('--cca-weights',type=float,nargs='+',default=[.01,.1,1.])
    p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--train-rounds',type=int,default=4)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--check-only',action='store_true')
    # Same pre-specified validation guards as the earlier DCCA experiment.
    p.set_defaults(max_far=.001,min_impostor_mean=96.,min_variable_bits=256,max_constant_probe=.01)
    return p


def train(data,args,dest,fusion,weight,seed,reporter,completed,total,start):
    torch.manual_seed(seed)
    model=DCCAFusionHash(ModelConfig(fusion=fusion,classes=2*len(data.split['train'])))
    digest=hashlib.sha256()
    for name,value in model.state_dict().items():
        digest.update(name.encode()); digest.update(value.numpy().tobytes())
    base=dict(fusion=fusion,cca_weight=weight,seed=seed,model_config=model.configuration(),
              initial_state_sha256=digest.hexdigest(),parameters=sum(p.numel() for p in model.parameters()))
    optimizer=torch.optim.Adam(model.parameters(),lr=args.lr,weight_decay=1e-5)
    val=bank(data,data.plans['val'])
    best,selected,history=None,None,[]
    label=f'{fusion} lambda={weight:g} seed={seed}'
    for epoch in range(args.epochs+1):
        losses=[]
        if epoch:
            model.train()
            model.beta.fill_([1.,2.,5.,10.][min(3,(epoch-1)*4//args.epochs)])
            plan=enrollment_plan(data.rows,data.split['train'],seed=2000+epoch)
            x=bank(data,plan)
            batches=identity_batches(plan,args.batch_size,args.train_rounds,
                np.random.default_rng(np.random.SeedSequence([seed,epoch,47])))
            for uid,qid in batches:
                uid,qid=torch.as_tensor(uid),torch.as_tensor(qid)
                out=model.forward_details(torch.cat((x['ef'][uid],x['qf'][qid])),
                                          torch.cat((x['ep'][uid],x['qp'][qid])))
                loss,parts=objective(model,out,torch.cat((uid,uid)),weight,.001,32,.01,.01)
                if not torch.isfinite(loss):
                    raise FloatingPointError(label)
                optimizer.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
                optimizer.step()
                losses.append({k:float(v.detach()) for k,v in dict(loss=loss,**parts).items()})
        value=metrics(model,val,data.plans['val'])
        key,reasons=selection(value,args)
        meta=dict(**base,epoch=epoch,beta=float(model.beta),validation=value,
                  guard_passed=not reasons,guard_failures=reasons,selection_key=list(key))
        if epoch==0:
            write_json(dest/'epoch0_diagnostic.json',meta)
        elif best is None or key>best:
            best,selected=key,meta
            save(dest/'best.pt',model,meta)
            write_json(dest/'best.json',meta)
        history.append(dict(epoch=epoch,beta=float(model.beta),
            loss=float(np.mean([v['loss'] for v in losses])) if losses else None,
            batch_cca=float(np.mean([v['cca_correlation'] for v in losses])) if losses else None,
            ce=float(np.mean([v['ce'] for v in losses])) if losses else None,
            validation_hd=value['genuine']['mean'],validation_within32=value['genuine']['within_t'],
            validation_far=value['impostor']['within_t'],guard_passed=not reasons))
        if epoch%10==0 or epoch==args.epochs:
            done=completed+epoch
            reporter.update(dict(stage='training',detail=label,done=done,total=total,validation=value,
                eta_seconds=(time.perf_counter()-start)/done*(total-done) if done else None),True)
    write_csv(dest/'history.csv',list(history[0]),history)
    return dict(**selected,checkpoint=str(dest/'best.pt'))


def evaluate(model,data,bch,dest,reporter):
    dest.mkdir(parents=True)
    plan=data.plans['test']; x=bank(data,plan)
    enrolled,query=infer(model,x['ef'],x['ep']),infer(model,x['qf'],x['qp'])
    value,hd=distances(enrolled,query,plan)
    helpers=bch.sketch(enrolled)
    ai,qi=np.indices(hd.shape); ai,qi=ai.ravel(),qi.ravel()
    exact,valid=np.zeros(len(ai),bool),np.zeros(len(ai),bool)
    started=time.perf_counter()
    for offset in range(0,len(ai),256):
        a,q=ai[offset:offset+256],qi[offset:offset+256]
        recovered,found=bch.recover(query[q],helpers[a])
        valid[offset:offset+len(a)]=found
        exact[offset:offset+len(a)]=found & (recovered==enrolled[a]).all(1)
        done=min(offset+256,len(ai))
        reporter.update(dict(stage='BCH',detail=dest.name,done=done,total=len(ai),
            eta_seconds=(time.perf_counter()-started)/done*(len(ai)-done)))
    exact,valid=exact.reshape(hd.shape),valid.reshape(hd.shape)
    if not exact[hd<=32].all():
        raise AssertionError('BCH failed within t=32')
    bch_metrics={name:dict(count=int(mask.sum()),exact_recovery=float(exact[mask].mean()),
                         wrong_candidate=float((valid[mask]&~exact[mask]).mean()))
                 for name,mask in masks(plan).items()}
    guesses=np.concatenate((np.zeros_like(enrolled),np.ones_like(enrolled)))
    recovered,found=bch.recover(guesses,np.tile(helpers,(2,1)))
    bch_metrics['constant_probe']=float((found & (recovered==np.tile(enrolled,(2,1))).all(1)).reshape(2,-1).any(0).mean())
    # One pre-specified, different-person replacement per genuine query.
    # This is a limited input probe, NOT an optimized helper-data attack.
    labels=np.asarray(plan['labels'])
    people=np.asarray([plan['users'][i]['person'] for i in labels])
    rng=np.random.default_rng(1851)
    partner=np.asarray([rng.choice(np.flatnonzero(people!=p)) for p in people])
    probes={}
    for name,(f,p) in dict(replace_palmprint=(x['qf'][partner],x['qp']),
                          replace_palmvein=(x['qf'],x['qp'][partner])).items():
        bits=infer(model,f,p)
        recovered,found=bch.recover(bits,helpers[labels])
        success=found & (recovered==enrolled[labels]).all(1)
        probes[name]=dict(count=len(bits),exact_recovery=float(success.mean()),
                          mean_hamming=float((bits!=enrolled[labels]).sum(1).mean()))
    with torch.no_grad():
        left,right=model.project(*[torch.from_numpy(v) for v in data.embeddings])
    correlation,fitted=audit(left,right,data)
    write_json(dest/'correlation.json',correlation)
    np.savez_compressed(dest/'train_canonical_directions.npz',**{k:v.numpy() for k,v in fitted.items()})
    np.savez_compressed(dest/'private_codes.npz',enrollment=enrolled,query=query,labels=labels)
    np.savez_compressed(dest/'distances.npz',hamming=hd,exact=exact)
    np.savez_compressed(dest/'public_sketch.npz',helper=helpers)
    result=dict(distance=value,bch=bch_metrics,modality_probes=probes,full_FE=False,
        protocol='mean of 5 input embeddings -> per-modality projection -> fusion -> hash -> sign at 0; query: 1 pair',
        note='Exact registered-bit recovery, not cryptographic security strength; 640 serialized helper bits, no saved tau.')
    write_json(dest/'metrics.json',result)
    return dict(genuine_hd=value['genuine']['mean'],genuine_within32=value['genuine']['within_t'],
        genuine_exact_BCH=bch_metrics['genuine_same_hand']['exact_recovery'],
        impostor_hd=value['impostor']['mean'],impostor_exact_BCH=bch_metrics['impostor_different_person']['exact_recovery'],
        same_person_other_hand_exact_BCH=bch_metrics['same_person_other_hand']['exact_recovery'],
        eer=value['eer_discrete'],variable_bits=value['variable_bits'],constant_probe=bch_metrics['constant_probe'],
        train_correlation=correlation['splits']['train']['mean'],test_correlation=correlation['splits']['test']['mean'],
        query_correlation=correlation['splits']['test']['query_only']['mean'],
        test_shuffle=correlation['test_controls']['other_person_shuffle']['mean'],
        within_hand_shuffle=correlation['test_controls']['within_hand_capture_shuffle']['mean'],
        replace_palmprint=probes['replace_palmprint']['exact_recovery'],replace_palmvein=probes['replace_palmvein']['exact_recovery'])


def report(output,rows,reference,data,elapsed,args):
    text=['# 장문·장정맥 DCCA 실험'+(' — SMOKE ONLY' if args.smoke else ''), '',
        'CompNet·LaKNet 고정. 기존 사람 분할 TRAIN 58 / VAL 20 / TEST 20명을 유지하고, 같은 사람의 양손은 같은 분할에 묶었다.',
        '등록은 모달리티별 5장 평균, 질의는 남은 각 1장. TEST는 40개 손, 진짜 비교 199쌍, 다른 사람 비교 7,562쌍이다.',
        f'초기화 seed {args.seeds}, 각 {args.epochs} epochs. λ 후보 {args.cca_weights} 중 융합 방식별 공통 λ와 각 체크포인트를 VAL 복구 성능으로만 선택했다. epoch 0은 선택에서 제외했다.',
        '각 분기 512→128(GELU)→32. Concat은 64차원, Gated는 32차원으로 융합한다. 이후 Linear→512(ReLU)→512→threshold 0. 학습은 기존 MDH 분류·양자화·균형 손실 + λ×DCCA 손실이다.',
        'DCCA는 32개 정준 상관의 평균을 높인다. 표의 상관은 TRAIN에서 적합한 방향을 고정한 뒤 TEST에서 계산한 signed Pearson 평균이며, TEST에서 CCA를 다시 적합하지 않았다.', '',
        '| 조건 | 학습 상관 | 시험 상관 | 타인 대응 shuffle | 동일 손 평균 오류 | ≤32 / BCH 정확 복구 | 타인 BCH 복구 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    aggregated={}
    for condition in sorted({r['condition'] for r in rows}):
        group=[r for r in rows if r['condition']==condition]
        keys=['train_correlation','test_correlation','test_shuffle','genuine_hd','genuine_within32','impostor_exact_BCH',
              'impostor_hd','query_correlation','within_hand_shuffle','replace_palmprint','replace_palmvein']
        stats={k:dict(mean=float(np.mean([r[k] for r in group])),std=float(np.std([r[k] for r in group]))) for k in keys}
        aggregated[condition]=stats
        f=lambda k,pct=False: (f"{100*stats[k]['mean']:.2f}% ± {100*stats[k]['std']:.2f}pp" if pct else
                               f"{stats[k]['mean']:.4f} ± {stats[k]['std']:.4f}")
        far=stats['impostor_exact_BCH']
        far_text=f"{100*far['mean']:.4f}% ± {100*far['std']:.4f}pp"
        text.append(f"| {condition} | {f('train_correlation')} | {f('test_correlation')} | {f('test_shuffle')} | {f('genuine_hd')} | {f('genuine_within32',True)} | {far_text} |")
    text += ['', f'±는 같은 사람 분할에서 모델 초기화 {len(args.seeds)}회 간 표준편차이며, 독립적인 데이터 분할 반복이 아니다.',
        f"원 임베딩의 선형 기준(PCA32+CCA, 모두 TRAIN 적합): 학습 상관 {reference['splits']['train']['mean']:.4f}, 시험 상관 {reference['splits']['test']['mean']:.4f}, 타인 shuffle {reference['test_controls']['other_person_shuffle']['mean']:.4f}.",
        '서로 다른 추출기의 동일 좌표끼리 상관을 내는 대신, TRAIN에서 찾은 정준 방향에서 비교했다. 이 값만으로 장문·장정맥의 생물학적 상관이나 인과관계를 판단하지 않는다.',
        '같은 손 내 촬영 순서를 섞는 대조군 및 사람 단위 bootstrap 구간은 각 correlation.json에 기록했다. 촬영 번호가 같다는 것이 동시 촬영/동일 세션임은 확인되지 않았다.',
        '원 임베딩 τ=0 단독 기준: 장문 64.63비트 / 2.01%, 장정맥 42.95비트 / 45.23%. 이 둘은 학습형 단일모달 hash head가 없는 기준이므로 융합 자체의 이득과 학습 head의 이득을 분리하지 못한다.',
        '타인 수락 및 한 모달리티 교체는 경험적 평가이다. 보조정보 공격에 대한 보안 증명이 아니다. 전체 FE 키 생성/복구가 아닌 기존 BCH의 등록 비트 정확 복원이다.',
        '학습에는 시험 인물/영상이 들어가지 않는다. CompNet 외부 사전학습 데이터와 현 데이터 간 인물 중복 여부는 독립적으로 확인되지 않았다.',
        f'실행 시간: {elapsed:.1f}초. 선택 잠금: selection_complete.json. 모든 checkpoint/소스/입력 해시 보존.', '']
    write_json(output/'aggregate.json',aggregated)
    (output/'REPORT.md').write_text('\n'.join(text),encoding='utf-8')


def main():
    args=parser().parse_args()
    if args.smoke:
        args.epochs,args.train_rounds,args.seeds,args.cca_weights=2,1,args.seeds[:1],args.cca_weights[:2]
    if min(args.epochs,args.threads,args.train_rounds)<1 or args.batch_size<2 or args.lr<=0:
        raise ValueError('Invalid positive training parameter')
    if not args.seeds or len(set(args.seeds))!=len(args.seeds) or min(args.seeds)<0:
        raise ValueError('Need distinct nonnegative seeds')
    if not args.cca_weights or len(set(args.cca_weights))!=len(args.cca_weights) or any(not np.isfinite(w) or w<=0 for w in args.cca_weights):
        raise ValueError('Need distinct positive finite weights')
    torch.set_num_threads(args.threads); torch.use_deterministic_algorithms(True)
    data=Data(args.source_run)
    print('Frozen paired inputs:',{s:len(ids) for s,ids in data.indices.items()},'CPU',flush=True)
    if args.check_only:
        print('Input and split checks passed; no output or training.'); return
    output=args.output_dir/(('SMOKE_' if args.smoke else '')+'palm_dcca_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir(parents=True)
    print('OUTPUT:',output,flush=True)
    reporter=Reporter(output,args.smoke); start=time.perf_counter()
    try:
        files=list(Path(__file__).parent.glob('*.py'))+list(Path(__file__).parent.glob('*.md'))
        files+=list((ROOT/'reproduce_basline/dcca_fusion').glob('*.py'))
        files += [ROOT/p for p in ['reproduce_basline/models.py','reproduce_basline/protocol.py',
            'reproduce_basline/evaluation.py','reproduce_basline/run.py','reproduce_basline/bch.py',
            'reproduce_basline/bch_bridge.cpp','BCH/BCH.cpp','BCH/BCH.hpp',
            'scripts/palm_tau0/data.py','scripts/palm_tau0/metrics.py','scripts/common/runtime.py']]
        hashes={str(p):sha256(p) for p in files}
        for p in files:
            dest=output/'source'/p.relative_to(ROOT); dest.parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(p,dest)
        write_json(output/'config.json',dict(arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
            input_hashes=data.hashes,source_hashes=hashes,torch=str(torch.__version__),numpy=np.__version__,
            person_split=data.split,n=512,t=32,extractors_frozen=True,threshold=0))
        write_json(output/'plans.json',data.plans)
        weights=[0.]+sorted(args.cca_weights); records=[]
        total=2*len(weights)*len(args.seeds)*args.epochs
        for seed in args.seeds:
            for fusion in ('concat','gated'):
                for w in weights:
                    dest=output/'training'/f'{fusion}_lambda{w:g}_seed{seed}'; dest.mkdir(parents=True)
                    records.append(train(data,args,dest,fusion,w,seed,reporter,len(records)*args.epochs,total,start))
                    write_json(output/'validation_candidates.json',records)
        chosen,choices=select_global_weights(records,sorted(args.cca_weights))
        for fusion in ('concat','gated'):
            for seed in args.seeds:
                assert len({r['initial_state_sha256'] for r in records if r['fusion']==fusion and r['seed']==seed})==1
        endpoints=[r for r in records if r['cca_weight'] in (0.,chosen[r['fusion']])]
        frozen={r['checkpoint']:sha256(r['checkpoint']) for r in endpoints}
        write_json(output/'selection_complete.json',dict(selected_weights=chosen,validation_choices=choices,
            checkpoints=frozen,test_used_for_selection=False,epoch_zero_eligible=False,locked_at=datetime.now().isoformat()))
        # First TEST forward/correlation only after all model selections are frozen.
        reference,transform=linear_reference(data)
        write_json(output/'linear_correlation_reference.json',reference)
        np.savez_compressed(output/'linear_reference_transforms.npz',**{k:v.numpy() for k,v in transform.items()})
        bch=BCHSketch(output/'bch',32); rows=[]
        for index,r in enumerate(endpoints):
            model=DCCAFusionHash(ModelConfig(**r['model_config'])); restore(r['checkpoint'],model); model.eval()
            condition=condition_name(r['fusion'],r['cca_weight'])
            reporter.update(dict(stage='evaluation',detail=f'{condition} seed={r["seed"]}',done=index,total=len(endpoints)),True)
            result=evaluate(model,data,bch,output/'evaluation'/f'{condition}_seed{r["seed"]}',reporter)
            rows.append(dict(condition=condition,seed=r['seed'],cca_weight=r['cca_weight'],epoch=r['epoch'],**result))
            write_csv(output/'comparison.csv',list(rows[0]),rows); write_json(output/'comparison.json',rows)
        assert data.unchanged()
        assert all(sha256(p)==h for p,h in hashes.items())
        assert all(sha256(p)==h for p,h in frozen.items())
        assert all(np.isclose(r['genuine_within32'],r['genuine_exact_BCH']) for r in rows)
        elapsed=time.perf_counter()-start
        report(output,rows,reference,data,elapsed,args)
        write_json(output/'status.json',dict(state='complete',smoke=args.smoke,elapsed_seconds=elapsed,
            trained_candidates=len(records),evaluated_endpoints=len(rows),inputs_unchanged=True,
            sources_unchanged=True,selected_checkpoints_unchanged=True))
        print('COMPLETE:',output/'REPORT.md',flush=True)
    except BaseException as error:
        write_json(output/'status.json',dict(state='failed',error=repr(error),elapsed_seconds=time.perf_counter()-start))
        raise


if __name__=='__main__':
    main()
