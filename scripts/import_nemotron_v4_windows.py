#!/usr/bin/env python3
"""Bounded deterministic spread of pinned public Nemotron v4 train windows.

Same conservative normalize_row gate; only original, complete JSONL lines
retained after all safety/structural checks. No raw corpus persistence, no
tools run, no credentials. Official source Xet ETag and total bytes checked;
full source SHA cannot be recomputed from partial windows. Absolute byte offset
recorded instead of inventing absolute row ordinal in sampled ranges.
"""
from __future__ import annotations
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import import_public_agentic as gate
from scripts.import_public_tool_calls_mini import holdout_hashes,prompt_hashes

PUBLISHER_SIZE=10691196106
PUBLISHER_XET="38059b0507bdee542206afb10f8b85f115f3eb1d66e1a53fe37e41cba18ed0d6"
PUBLISHER_SHA="fd0594764bebf79e60887fbef08169e8b68912d66a46d3e1b622b47c57e6430e"
URL=f"{gate.RESOLVE}/tool_calling.jsonl"

def fetch_window(start,size):
 import requests
 end=start+size-1
 errors=[]
 for attempt in range(3):
  try:
   with requests.get(URL,headers={"Range":f"bytes={start}-{end}","Accept-Encoding":"identity",
          "User-Agent":"AgenticDataFactory/2.0 public-SFT-bounded"},timeout=(8,40),stream=True) as response:
    if response.status_code in (401,403,404):return None,{"start":start,"status":"public_unavailable","http":response.status_code}
    if response.status_code!=206:raise RuntimeError(f"HTTP {response.status_code}")
    rg=response.headers.get("Content-Range","")
    if rg!=f"bytes {start}-{end}/{PUBLISHER_SIZE}":raise RuntimeError("unexpected Content-Range")
    if response.headers.get("ETag","").strip('"')!=PUBLISHER_XET:raise RuntimeError("source ETag mismatch")
    raw=response.raw.read(size+1)
   if len(raw)!=size:raise RuntimeError("incomplete window")
   return raw,{"start":start,"end":end,"rows_examined":0,"accepted":0,"bytes":len(raw),"range_sha256":hashlib.sha256(raw).hexdigest(),"etag":PUBLISHER_XET,"status":"download_verified_range"}
  except Exception as e:
   errors.append(type(e).__name__ + ((":"+str(e)) if type(e) is RuntimeError else ""))
   time.sleep(1+attempt)
 return None,{"start":start,"end":end,"status":"range_unavailable","errors":errors}

def curate(a):
 output=a.output
 if output.exists() and any(output.iterdir()):raise FileExistsError("new output required")
 output.mkdir(parents=True,exist_ok=True)
 blocked,checks=holdout_hashes(a.holdout,a.hashfiles)
 size=a.window_mib*2**20
 if not 2<=a.windows<=16 or not 1<=a.window_mib<=8 or not 1<=a.workers<=4:raise ValueError("bounded window config")
 # Pinned offsets (not adaptive to model scores), wide spread; initial prefix
 # already attempted by prior run, choose interior equally-spaced windows.
 starts=list(a.offsets) if a.offsets else [((PUBLISHER_SIZE-size)*i//(a.windows+1)//4096)*4096 for i in range(1,a.windows+1)]
 if not 1<=len(starts)<=16 or any(not 0<offset<=PUBLISHER_SIZE-size for offset in starts) or any(b-a<size for a,b in zip(sorted(starts),sorted(starts)[1:])):raise ValueError("overlapping or invalid offsets")
 accepted=[];seen=set();ids=set();rejected=Counter();examined=downloaded=0;sources=[]
 with ThreadPoolExecutor(max_workers=a.workers) as pool:
  for start,result in zip(starts,pool.map(lambda x:fetch_window(x,size),starts)):
   raw,meta=result;sources.append(meta)
   if raw is None:
    print(json.dumps({"window":start,"status":meta["status"]}),flush=True);continue
   downloaded+=len(raw)
   # At arbitrary offsets both boundary fragments are discarded, even if
   # accidentally parseable, and every retained line has a newline delimiter.
   parts=raw.split(b"\n");pos=start+len(parts[0])+1
   for line in parts[1:-1]:
    offset=pos;pos+=len(line)+1;examined+=1;meta["rows_examined"]+=1
    if not line or len(line)>gate.MAX_LINE_BYTES:
     rejected["invalid_or_oversized_line"]+=1;continue
    try:
     r=gate.normalize_row(json.loads(line),source_split="tool_calling",raw_index=offset,raw_sha256=gate.sha256(line))
     r["metadata"].update(source_row_index=None,source_byte_offset=offset)
     ident=r["metadata"]["id"];key=gate.fingerprint_prompt(r["messages"])
     if prompt_hashes(r["messages"])&blocked:raise gate.Reject("prior_or_holdout_overlap")
     if key in seen or ident in ids:raise gate.Reject("duplicate")
     if len(accepted)<a.target:
      accepted.append(r);ids.add(ident);seen.add(key);meta["accepted"]+=1
    except gate.Reject as e:rejected[str(e)]+=1
    except (ValueError,TypeError,KeyError,RecursionError,UnicodeDecodeError):rejected["parse_or_schema_error"]+=1
   print(json.dumps({"window":start,"scanned":examined,"accepted":len(accepted),"bytes":downloaded}),flush=True)
   del raw,parts
 try:
  m=gate._finalize(output,a.target,accepted,examined,rejected,downloaded,sources,
          None if all(s["status"]=="download_verified_range" for s in sources) else "some bounded ranges unavailable",
          blocked,list(a.holdout)+list(a.hashfiles),method="pinned_range")
 except RuntimeError:
  m=json.loads((output/"manifest.json").read_text())
 m.update({"selection_strategy":"predeclared interior byte windows (explicit offsets when supplied); boundary fragments discarded; source offsets not row ordinal",
           "publisher_size":PUBLISHER_SIZE,"publisher_xet":PUBLISHER_XET,"publisher_full_file_sha256":PUBLISHER_SHA,
           "publisher_full_sha_recomputed":False,"gated":False,"private":False,
           "prior_and_holdout_exact_fingerprints":len(blocked),"prompt_isolation_sources":checks,
           "public_eval_gold_used":False})
 (output/"manifest.json").write_text(json.dumps(m,ensure_ascii=False,indent=2)+"\n")
 print(json.dumps({"status":m["status"],"accepted":len(accepted),"scanned":examined,"downloaded":downloaded,"rejections":dict(rejected)},ensure_ascii=False),flush=True)

if __name__=="__main__":
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("--output",required=True,type=Path);p.add_argument("--target",type=int,default=1000)
 p.add_argument("--offsets",nargs="*",type=int);p.add_argument("--windows",type=int,default=12);p.add_argument("--window-mib",type=int,default=4);p.add_argument("--workers",type=int,default=4)
 p.add_argument("--holdout",nargs="+",required=True,type=Path);p.add_argument("--hashfiles",nargs="+",required=True,type=Path)
 a=p.parse_args();curate(a)
