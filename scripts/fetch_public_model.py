#!/usr/bin/env python3
"""Fetch the official public Qwen model from ModelScope, verify HF size/SHA256.
No access token or private credentials. Output only into the explicit cache.
"""
import argparse
import concurrent.futures
import hashlib
import json
import subprocess
import time
import urllib.parse
from pathlib import Path
import requests


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--timeout',type=int,default=21600)
    args=p.parse_args(); end=time.monotonic()+args.timeout
    repo='Qwen/Qwen3.5-27B'; base='https://www.modelscope.cn/api/v1/models/'+repo+'/repo'
    response=requests.get('https://huggingface.co/api/models/'+repo+'?blobs=true',timeout=30);response.raise_for_status()
    meta=response.json()
    assert meta.get('cardData',{}).get('license')=='apache-2.0'
    files=[x for x in meta['siblings'] if not x['rfilename'].startswith('.')]
    args.directory.mkdir(parents=True,exist_ok=True)
    def verify(f,x):
        if not f.is_file() or f.stat().st_size!=x['size']:return False
        hash_=x.get('lfs',{}).get('sha256')
        if hash_:
            h=hashlib.sha256()
            with f.open('rb') as fd:
                for block in iter(lambda:fd.read(16*1024*1024),b''):h.update(block)
            if h.hexdigest()!=hash_:return False
        return True
    def download(x):
        name=x['rfilename']; assert '/' not in name and name not in ('..','.')
        final=args.directory/name; part=final.with_suffix(final.suffix+'.partial')
        if verify(final,x):print(f'cached {name}',flush=True);return
        for attempt in range(3):
            remaining=int(end-time.monotonic());
            if remaining<30:raise TimeoutError('deadline')
            url=base+'?'+urllib.parse.urlencode({'Revision':'master','FilePath':name})
            proc=subprocess.run(['curl','-fLsS','--connect-timeout','10','--max-time',str(remaining),'-C','-','-o',str(part),url],timeout=remaining+5)
            if proc.returncode==0 and verify(part,x):part.replace(final);print(f'verified {name} ({x["size"]:,} bytes)',flush=True);return
            # If the server ignored a resume or a corrupted file reached full length, start clean.
            if part.exists() and part.stat().st_size>=x['size']:part.unlink()
            print(f'retry {attempt+1}: {name}, bytes={part.stat().st_size if part.exists() else 0}',flush=True)
        raise RuntimeError(f'cannot obtain verified {name} from public source')
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(download,files))
    (args.directory/'public_provenance.json').write_text(json.dumps({'source':repo,'hf_commit':meta['sha'],'license':'apache-2.0','files':files},ensure_ascii=False,indent=2)+'\n')
    print('Complete verified public model',flush=True)
if __name__=='__main__':main()
