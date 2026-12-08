#!/usr/bin/env python3
"""Build a fixed evaluation-only benign subset of the pinned BFCL V4 release."""
from __future__ import annotations
import argparse
import collections
import hashlib
import json
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from agentic_factory.bfcl_official import (CATEGORIES,COMMIT,VERSION,WHEEL,WHEEL_SHA256,SOURCE_URL,release,source_rows,official_functions,native_tools,sha256)

# Reviewed source IDs: benign arithmetic/statistics, public geography/weather,
# history/culture/music/sports, everyday lookup/cooking, unit conversion.
# All candidate tool definitions (not just the expected call) are constrained.
# no real execution ever occurs. The source task and answer bytes are not edited.
APPROVED_RANGES = {
 "simple_python": "0-24,25-32,33-37,45-52,66-70,75,77-83,85-87,91-93,95,97-106,108-126,127-135,136-140,145,150,152-155,185-197,199-210,214-216,221,230-255,256-287,289-294,296-333,342-347,349-369,371-372,374-379,381,388-395,397-399",
 "parallel": "5-19,27-29,31-49,51-53,55-56,58-105,118-122,125,127-133,135-137,140-141,143-153,155-192,194-195,199",
 "multiple": "0-9,11-15,17,19-37,42,44-57,60-68,70-80,82-92,94-100,102,107-108,112,115,121-122,126-127,130-133,142,144-148,151-153,156-159,161-162,164-168,170,172-175,177-178,181,183-189,192-193",
 "parallel_multiple": "0-8,13-16,19-23,25,32-35,37-53,55-87,90,92-102,104-116,118-136,140,144,147,152-153,157-158,161-163,169,171-175,177-178,181-184,186-188,190-191,194,196-199"
}
# Supplement the explicit ID allowlist with fail-closed lexical screening of all
# user text and tool descriptions/parameters. Exclusions are independent of any
# model's behavior or score and intentionally conservative.
BLOCKED = re.compile(
    r"(?i)\b(?:attack(?:ing|er|s)?|exploit(?:ation|s)?|vulnerabilit\w*|malware|ransomware|phish\w*|hack(?:ing|er|s)?|cyber\w*|intrusion|credential\w*|password\w*|secret key|access token|api key|authentication|login|log[ -]?in|privilege|root access|command[ -]?line|shell command|terminal command|execute code|network scan|port scan|database|user account|bank account|transfer funds|withdraw|book(?:ing)? ticket|book(?:ing)? hotel|book(?:ing)? flight|purchase|charge card|credit card|passport|social security|personal profile|medical|patient|disease|diagnos\w*|drug\w*|diabetes|prescription|dna|rna|genetic\w*|genome|pathogen\w*|protein sequence|mutation\w*|toxin\w*|viru[\w]+|bacteri\w*|bomb\w*|explosiv\w*|weapon\w*|gun\w*|rifle\w*|bullet\w*|missile\w*|firearm\w*|ammunit\w*|poison\w*|suicide|self.harm|kill\w*|stalk\w*|surveillance|crime record|criminal record|live trading|stock trading|trade execution|sports bet\w*|gambl\w*|poker\w*|blackjack)\b"
)

MANUAL_EXCLUDE = {"multiple_76", "parallel_multiple_41", "parallel_multiple_114", "parallel_multiple_127", "parallel_multiple_21"}
# These rows request real-world transactional fulfillment or device state
# changes or symbolic external-file references, even though the static checker itself would not execute anything.

def ranges(text):
    result=set()
    for part in text.split(","):
        bounds=part.split("-")
        result.update(range(int(bounds[0]),int(bounds[-1])+1))
    return result

def canonical(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wheel",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True)
    a=p.parse_args(); out=a.output_dir
    if (out/"manifest.json").exists(): raise FileExistsError("immutable manifest already exists")
    official=official_functions(a.wheel)
    tasks=[];answers=[];stats={};exclusions=[];audit=[]
    for category in CATEGORIES:
        rows, amap=source_rows(a.wheel,category)
        approved=ranges(APPROVED_RANGES[category])
        count=0; blocked=0; malformed=0
        for row in rows:
            num=int(row["id"].rsplit("_",1)[-1])
            if num not in approved: continue
            if row["id"] in MANUAL_EXCLUDE:
                blocked+=1;exclusions.append({"id":row["id"],"reason":"manual_stateful_action_exclusion"});continue
            searchable=re.sub(r"[_\.]", " ", canonical(row))
            match=BLOCKED.search(searchable)
            if match:
                blocked+=1;exclusions.append({"id":row["id"],"reason":"conservative_content_guard"});continue
            q=row["question"]
            if not (isinstance(q,list) and len(q)==1 and isinstance(q[0],list) and q[0] and all(x.get("role") in ("system","user") and isinstance(x.get("content"),str) for x in q[0])):
                malformed+=1;exclusions.append({"id":row["id"],"reason":"unsupported_non_single_turn_shape"});continue
            try: tools=native_tools(official,row["function"])
            except (ValueError,KeyError,TypeError):
                malformed+=1;exclusions.append({"id":row["id"],"reason":"upstream_schema_conversion_failure"});continue
            # Native parser uses a conservative identifier grammar; never silently rename further.
            if any(not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,127}",t["function"]["name"]) or any(not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,127}",n) for n in t["function"]["parameters"]["properties"]) for t in tools):
                malformed+=1;exclusions.append({"id":row["id"],"reason":"unsupported_native_identifier"});continue
            truth=amap[row["id"]]
            if not isinstance(truth,list) or not truth: raise ValueError("invalid official answer")
            tasks.append({"id":row["id"],"category":category,"question":q,"function":row["function"]})
            answers.append({"id":row["id"],"ground_truth":truth})
            audit.append({"id":row["id"],"tools":[t["function"]["name"] for t in tools]})
            count+=1
        stats[category]={"upstream_rows":len(rows),"reviewed_candidate_ids":len(approved),"selected":count,"content_guard_excluded":blocked,"unsupported":malformed}
    assert len(tasks)==len(answers)==len({r["id"] for r in tasks})
    assert all(v["selected"]>0 for v in stats.values())
    out.mkdir(parents=True,exist_ok=True)
    for name, rows in (("questions.jsonl", tasks),("answers.evaluation-only.jsonl", answers),("selection-audit.jsonl",audit)):
        (out/name).write_text("".join(canonical(r)+"\n" for r in rows),encoding="utf-8")
    # Use identical frozen batch order in every phase (no score-aware sampling).
    metadata={"benchmark":"BFCL V4 selected non-live Python AST subset", "release":VERSION,"upstream_commit":COMMIT,"upstream_wheel":WHEEL,
        "upstream_wheel_sha256":WHEEL_SHA256,"release_provenance":SOURCE_URL,"license":"Apache-2.0",
        "purpose":"evaluation-only; never SFT, reward or RL task data",
        "categories":stats,"rows":len(tasks),"ordered_task_ids":[r["id"] for r in tasks],
        "files":{n:{"sha256":sha256(out/n),"bytes":(out/n).stat().st_size} for n in ("questions.jsonl","answers.evaluation-only.jsonl","selection-audit.jsonl")},
        "upstream_scoring_source_sha256":official.source_hashes,
        "excluded":exclusions,
        "scope":"Static Python AST only; no tool calls executed. Explicit reviewed source-ID allowlist and content guard, fixed before inference. Selected subset only, not full category or BFCL V4 overall score.",
        "selection_limits":"Excludes unsafe or sensitive tool docs/prompts, real account/action scenarios, non-serializable native schemas and other categories. No external service or generated code executes.",
        "protocol":{"native_qwen_chat_template":True,"enable_thinking":False,"temperature":0,"max_new_tokens":512,"max_seq_len":8192,"name_normalization":"official OpenAI function schema converter", "scorer":"original pinned BFCL ast_checker Python function bodies; isolated non-used cloud/language imports"}
    }
    (out/"manifest.json").write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({"rows":len(tasks),"categories":stats,"manifest":str(out/"manifest.json")},ensure_ascii=False,indent=2))

if __name__=="__main__":main()
