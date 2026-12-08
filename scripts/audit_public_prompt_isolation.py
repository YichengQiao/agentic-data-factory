#!/usr/bin/env python3
"""Answer-free public prompt/ID overlap audit against our bound train corpora.

Public evaluation packages and gold answers are never loaded. This reads only
pre-exported SHA256/ID fingerprint manifests from benchmark preparation.
"""
from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.qwen_native_sft import read_bound_jsonl
from agentic_factory.factory import atomic_text

TRAIN_ROOTS=['20261203-native-sft-data','20261202-rl-v1','20261203-v2-rl-train','20261204-scaled-v2-rl-train','20261204-office-v3-sft-candidates','20261204-office-v3-rl-train']
HEX=re.compile(r'[0-9a-f]{64}')

def hash_prompt(text,casefold=False):
    value=' '.join(text.split());return sha256((value.casefold() if casefold else value).encode('utf-8')).hexdigest()


def public_fingerprints(path:Path,kind:str):
    raw=path.read_bytes();m=json.loads(raw)
    if kind=='BFCL':
        if set(m)!={'source_questions_sha256','task_count','normalization','tasks'}:raise ValueError('unexpected BFCL fingerprint fields')
        rows=m['tasks'];assert m['task_count']==len(rows)
        allowed={'id','joined_whitespace_normalized_sha256','joined_casefold_sha256','user_turn_sha256','user_turn_casefold_sha256'}
        data=[]
        for r in rows:
            if set(r)!=allowed:raise ValueError('non-fingerprint BFCL row')
            data.append((r['id'],[r['joined_whitespace_normalized_sha256'],*r['user_turn_sha256']],[r['joined_casefold_sha256'],*r['user_turn_casefold_sha256']]))
    elif kind=='tau':
        if set(m)!={'benchmark','evaluation_only','normalization','rows'} or m['evaluation_only'] is not True:raise ValueError('unexpected tau fingerprint fields')
        data=[]
        for r in m['rows']:
            if set(r)!={'id','prompt_sha256'}:raise ValueError('non-fingerprint tau row')
            data.append((r['id'],r['prompt_sha256'],[]))
    else:raise ValueError('unrecognized public fingerprint format')
    ids=set();orig=set();fold=set()
    for ident,o,f in data:
        if not isinstance(ident,str) or not ident or ident in ids or not o or any(not isinstance(x,str) or not HEX.fullmatch(x) for x in [*o,*f]):raise ValueError('invalid public ID/hash')
        ids.add(ident);orig.update(o);fold.update(f)
    return ids,orig,fold,{'benchmark':kind,'rows':len(data),'sha256':sha256(raw).hexdigest(),'prompt_hashes':len(orig),'casefold_hashes':len(fold),'normalization':m['normalization'],'path':str(path)}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--runs-dir',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--bfcl-fingerprints',type=Path,required=True);p.add_argument('--tau-fingerprints',type=Path,required=True);a=p.parse_args(argv)
    sources=[];ids=set();orig=set();fold=set()
    for root in TRAIN_ROOTS:
        path=a.runs_dir/root/'rl_private_train.jsonl';mp=path.parent/'manifest.json';rows,_,binding=read_bound_jsonl(path,mp)
        localids=set();localorig=set();localfold=set()
        for t in rows:
            if t.get('split')!='train' or t.get('provenance',{}).get('synthetic') is not True:raise ValueError('non-train or non-original synthetic task')
            if t['id'] in ids or t['id'] in localids:raise ValueError('duplicate train identity across planned pools')
            localids.add(t['id']);localorig.add(hash_prompt(t['prompt']));localfold.add(hash_prompt(t['prompt'],True))
        if localorig&orig or localfold&fold or len(localorig)!=len(rows) or len(localfold)!=len(rows):raise ValueError('duplicate training prompts across pools')
        ids.update(localids);orig.update(localorig);fold.update(localfold);sources.append({'root':root,'rows':len(rows),'sha256':binding['sha256']})
    results=[]
    for kind,path in [('BFCL',a.bfcl_fingerprints),('tau',a.tau_fingerprints)]:
        pi,po,pf,rec=public_fingerprints(path,kind)
        rec.update(overlap_ids=len(pi&ids),overlap_prompt_sha256=len(po&orig),overlap_casefold_sha256=len(pf&fold),casefold_checked=bool(pf))
        if any(rec[x] for x in ('overlap_ids','overlap_prompt_sha256','overlap_casefold_sha256')):raise ValueError(f'public benchmark overlap: {kind}')
        results.append(rec)
    report={'status':'exact_fingerprint_isolation_passed','training_sources':sources,'training_unique_ids':len(ids),'training_unique_prompt_hashes':len(orig),'training_unique_casefold_hashes':len(fold),'public':results,'public_rows':sum(r['rows'] for r in results),
        'no_public_prompt_or_answer_loaded':True,'limitations':['Exact identity and normalized prompt collision audit only; not semantic disjointness or pretraining-contamination proof.','Tau source exports exact-case prompt hashes, BFCL exports exact and casefold; public hidden user simulator state not accessed.','If new external train sources are imported later, separately check their available prompts against these same frozen hashes.']}
    atomic_text(a.output,json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(report,ensure_ascii=False,indent=2));return 0
if __name__=='__main__':raise SystemExit(main())
