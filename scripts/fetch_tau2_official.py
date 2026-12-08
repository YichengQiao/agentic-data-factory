#!/usr/bin/env python3
"""Fetch the pinned official tau2 text-only benign evaluation subset by Git blob hash.
No benchmark outputs, third-party data, credentials, external business operation, or training use.
"""
import argparse, concurrent.futures, hashlib, json, os, pathlib, time
import requests
TAG='v0.2.0'
COMMIT='f8de30c298689cbe0117d76a378e7315a17e5bd8'
REPO='sierra-research/tau2-bench'

def get(url):
    with requests.Session() as s:
        s.trust_env=False  # the configured proxy fails TLS; direct public HTTPS retains TLS validation
        for i in range(4):
            try:
                r=s.get(url,timeout=(15,120));r.raise_for_status();return r.content
            except requests.RequestException:
                if i==3: raise
                time.sleep(2**i)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output-dir',type=pathlib.Path,required=True);ap.add_argument('--workers',type=int,default=8);args=ap.parse_args()
    out=args.output_dir;out.mkdir(parents=True,exist_ok=True);repo=out/'upstream';repo.mkdir(exist_ok=True)
    api=f'https://api.github.com/repos/{REPO}'
    treepath=out/'upstream-tree-v0.2.0.json'
    if treepath.exists(): tree=json.loads(treepath.read_text())
    else:
        raw=get(api+'/git/trees/'+COMMIT+'?recursive=1');tree=json.loads(raw);treepath.write_bytes(raw)
    assert tree['sha']==COMMIT and not tree.get('truncated') # commit tree endpoint returns commit id or tree id
    all_entries=tree['tree']
    def selected(x):
        path=x['path']
        return x['type']=='blob' and (path in ('README.md','LICENSE','pyproject.toml','pdm.lock') or path.startswith('src/') or path.startswith(('data/tau2/domains/airline/','data/tau2/domains/retail/','data/tau2/domains/mock/','data/tau2/user_simulator/')))
    entries=[x for x in all_entries if selected(x)]
    def fetch(x):
        p=repo/x['path'];p.parent.mkdir(parents=True,exist_ok=True)
        raw=p.read_bytes() if p.exists() else get(f'https://raw.githubusercontent.com/{REPO}/{COMMIT}/'+x['path'])
        blob=hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()
        if len(raw)!=x['size'] or blob!=x['sha']:
            raise ValueError('publisher blob mismatch '+x['path'])
        if not p.exists():
            tmp=p.with_suffix(p.suffix+'.partial');tmp.write_bytes(raw);os.replace(tmp,p)
        return {'path':x['path'],'bytes':x['size'],'git_blob_sha1':x['sha'],'sha256':hashlib.sha256(raw).hexdigest()}
    files=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures=[ex.submit(fetch,x) for x in entries]
        for f in concurrent.futures.as_completed(futures):
            files.append(f.result());print(f'Verified {len(files)}/{len(entries)} {files[-1]["path"]}',flush=True)
    manifest={'status':'complete','repo':REPO,'tag':TAG,'commit':COMMIT,'license':'MIT','source':'Official pinned GitHub blobs','included_domains':['airline','retail','mock'],'exclusions':'Other domains, web/leaderboard/reference model runs and generated result data are not downloaded. Official Python sources unchanged; runtime wrapper must enforce allowed domains. Evaluation-only artifacts, not to be used for training.','files':sorted(files,key=lambda x:x['path'])}
    (out/'upstream-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
if __name__=='__main__': main()
