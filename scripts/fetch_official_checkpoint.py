#!/usr/bin/env python3
"""Resumable public checkpoint fetch; verify publisher's immutable HF snapshot.
Weight bytes may come from its official ModelScope mirror, but must match the
upstream LFS SHA256. No tokens, credentials, authentication or private endpoints.
"""
from __future__ import annotations
import argparse,concurrent.futures,hashlib,json,os,subprocess,time,urllib.parse
from pathlib import Path
import requests

def atomic_json(p,obj):
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n');os.replace(tmp,p)

def verify(path,item):
    if not path.is_file() or path.stat().st_size != item['size']:return False,None
    lfs=item.get('lfs') or {};expected=lfs.get('sha256')
    sha=hashlib.sha256();git=hashlib.sha1();git.update(f"blob {item['size']}\0".encode())
    with path.open('rb') as fd:
        for block in iter(lambda:fd.read(16*1024*1024),b''):
            sha.update(block)
            if not expected:git.update(block)
    actual=sha.hexdigest()
    if expected and actual!=expected:return False,actual
    if not expected and item.get('blobId') and git.hexdigest()!=item['blobId']:return False,actual
    return True,actual

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',default='Qwen/Qwen3.6-27B');p.add_argument('--directory',type=Path,required=True);p.add_argument('--workers',type=int,default=8);p.add_argument('--file-timeout',type=int,default=14400);p.add_argument('--attempts',type=int,default=5);a=p.parse_args()
    if not (1<=a.workers<=8 and 1<=a.attempts<=10 and a.file_timeout>60):p.error('bounded workers/attempts/file timeout required')
    if not a.repo.startswith('Qwen/') or any(x in a.repo for x in ['..','?','\\']):p.error('this downloader supports public Qwen publisher repos only')
    a.directory.mkdir(parents=True,exist_ok=True);meta_path=a.directory/'upstream-manifest.json'
    if meta_path.exists():meta=json.loads(meta_path.read_text());assert meta['repo']==a.repo
    else:
        r=requests.get('https://huggingface.co/api/models/'+a.repo+'?blobs=true',timeout=30);r.raise_for_status();d=r.json();assert d.get('cardData',{}).get('license')=='apache-2.0'
        files=[x for x in d['siblings'] if not x['rfilename'].startswith('.')];assert all(x.get('size') is not None for x in files)
        meta={'repo':a.repo,'revision':d['sha'],'license':'Apache-2.0','files':files,'size':sum(x['size'] for x in files)};atomic_json(meta_path,meta)
    print(f"snapshot {meta['repo']}@{meta['revision']} {meta['size']:,} bytes / {len(meta['files'])} files",flush=True)
    def fetch(item):
        n=item['rfilename'];assert '/' not in n and n not in ('.','..');f=a.directory/n;part=f.with_name(n+'.partial')
        okay,digest=verify(f,item)
        if okay:print('cached',n,flush=True);return {'name':n,'size':item['size'],'sha256':digest,'publisher_sha256':(item.get('lfs') or {}).get('sha256')}
        if f.exists():raise RuntimeError('existing final file mismatch; choose fresh directory: '+n)
        hf=f"https://huggingface.co/{a.repo}/resolve/{meta['revision']}/{urllib.parse.quote(n)}"
        ms='https://www.modelscope.cn/api/v1/models/'+a.repo+'/repo?'+urllib.parse.urlencode({'Revision':'master','FilePath':n})
        urls=[ms,hf] if n.endswith('.safetensors') else [hf,ms]
        for i in range(a.attempts):
            url=urls[i%len(urls)]
            if part.exists() and part.stat().st_size>item['size']:part.unlink()
            if part.exists() and part.stat().st_size==item['size']:
                okay,digest=verify(part,item)
                if okay:part.replace(f);return {'name':n,'size':item['size'],'sha256':digest,'publisher_sha256':(item.get('lfs') or {}).get('sha256')}
                part.unlink()
            proc=subprocess.run(['curl','-fLsS','--connect-timeout','12','--max-time',str(a.file_timeout),'--speed-limit','1024','--speed-time','120','-C','-','-o',str(part),url],timeout=a.file_timeout+20)
            if proc.returncode==0:
                okay,digest=verify(part,item)
                if okay:part.replace(f);print(f'verified {n} {item["size"]:,} bytes',flush=True);return {'name':n,'size':item['size'],'sha256':digest,'publisher_sha256':(item.get('lfs') or {}).get('sha256')}
                # A full mismatching file must not be resumed with a different source.
                if part.exists():part.unlink()
            print(f'attempt {i+1}/{a.attempts} {n} partial={part.stat().st_size if part.exists() else 0}',flush=True);time.sleep(min(10,2**i))
        raise RuntimeError('cannot obtain checksum-verified file '+n)
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:verified=list(pool.map(fetch,meta['files']))
    config=json.loads((a.directory/'config.json').read_text());assert not config.get('quantization_config'),'not a native checkpoint'
    # Validate the safetensors header without importing torch or loading weights.
    dtypes={}; tensors=0
    for f in a.directory.glob('*.safetensors'):
        with f.open('rb') as fd:
            h=int.from_bytes(fd.read(8),'little');assert 0<h<100_000_000;header=json.loads(fd.read(h))
        for key,val in header.items():
            if key=='__metadata__':continue
            dtypes[val['dtype']]=dtypes.get(val['dtype'],0)+1;tensors+=1
    assert dtypes.get('BF16',0)>0 and not any(k in dtypes for k in ('I8','I4','U8','U4')),(dtypes,config.get('quantization_config'))
    complete={'status':'complete','repo':a.repo,'revision':meta['revision'],'license':meta['license'],'bytes':sum(x['size']for x in verified),'verified_files':verified,'safetensors_tensor_dtypes':dtypes,'tensor_count':tensors,'quantization_config':None};atomic_json(a.directory/'verified-checkpoint.json',complete);print('COMPLETE native checkpoint',json.dumps({k:v for k,v in complete.items() if k!='verified_files'}),flush=True)
if __name__=='__main__':main()
