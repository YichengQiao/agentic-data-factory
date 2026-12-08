"""Parse visible Qwen native XML function calls for benign offline benchmarks.

The native template renders strings as plain text and all other values with
JSON serialization. Reconstruct those typed values exactly; never execute
calls, infer omitted arguments, repair malformed JSON, or coerce invalid types.
"""
from __future__ import annotations

import json
import math
import re
from typing import Any

_BLOCK = re.compile(r'<tool_call>\s*<function=([^<>\s=]+)>\s*(.*?)</function>\s*</tool_call>', re.DOTALL)
_PARAM = re.compile(r'<parameter=([^<>\s=]+)>\s*(.*?)\s*</parameter>', re.DOTALL)
_EOS = ('<|im_end|>', '<|endoftext|>')
_MARKERS = ('<tool_call', '</tool_call', '<function=', '</function', '<parameter=', '</parameter', '<tool_response', '</tool_response', '<think>', '</think>', '<|')


def _json(value: str) -> Any:
    def unique_pairs(pairs):
        d = {}
        for k,v in pairs:
            if k in d:
                raise ValueError('duplicate nested JSON key')
            d[k] = v
        return d
    def no_nonfinite(x):
        raise ValueError('nonfinite JSON value')
    return json.loads(value,object_pairs_hook=unique_pairs,parse_constant=no_nonfinite)


def _validate_type(value: Any, typ: str) -> bool:
    if typ == 'null': return value is None
    if typ == 'boolean': return type(value) is bool
    if typ == 'integer': return type(value) is int
    if typ == 'number': return type(value) in (int, float) and (not isinstance(value,float) or math.isfinite(value))
    if typ == 'array': return isinstance(value, list)
    if typ == 'object': return isinstance(value, dict)
    if typ == 'string': return isinstance(value, str)
    raise ValueError(f'unsupported schema type: {typ}')


def _types(schema: dict) -> set[str]:
    raw=schema.get('type')
    if isinstance(raw,str):
        return {raw}
    if isinstance(raw,list):
        if not raw or not all(isinstance(x,str) for x in raw): raise ValueError('invalid union type')
        return set(raw)
    # JSON Schema unions commonly produced by Pydantic; do not invent types.
    for keyword in ('anyOf','oneOf'):
        if keyword in schema:
            types=set()
            for branch in schema[keyword]:
                types.update(_types(branch))
            return types
    # BFCL schemas sometimes use the shorthand Python-family type labels.
    # In an enum without a declared type use the literal values' types.
    if schema.get('enum'):
        types=set()
        for x in schema['enum']:
            types.add({str:'string',int:'integer',float:'number',bool:'boolean',type(None):'null',list:'array',dict:'object'}[type(x)])
        return types
    if 'properties' in schema or 'additionalProperties' in schema: return {'object'}
    if 'items' in schema: return {'array'}
    return set()


def _typed(raw: str, schema: dict) -> Any:
    types=_types(schema)
    synonyms={'int':'integer','float':'number','double':'number','list':'array','dict':'object','bool':'boolean','str':'string','tuple':'array'}
    types={synonyms.get(t,t) for t in types}
    if types=={'string'}: return raw
    if not types:
        # No schema type: preserve JSON values when syntactically valid;
        # otherwise only a raw string is available in the XML representation.
        try: return _json(raw)
        except json.JSONDecodeError: return raw
    try:
        value=_json(raw)
    except json.JSONDecodeError:
        if 'string' in types: return raw
        raise ValueError('non-string argument is not valid JSON') from None
    if any(_validate_type(value,t) for t in sorted(types)):
        # For union with a plain string, only JSON primitives explicitly
        # supported by the union take precedence; e.g. null for nullable string.
        return value
    if 'string' in types: return raw
    raise ValueError(f'argument does not match schema type(s) {sorted(types)}')


def parse_native_function_calls(text: str, tools: list[dict], *, max_calls: int=32, max_chars: int=256_000) -> dict:
    """Convert native XML completion to an OpenAI-style assistant message.

    `arguments` are Python dicts (not serialized JSON strings). Natural-language
    assistant content is valid when there are no calls. Preserve visible prose
    before tool calls. Raise ValueError on malformed calls, argument names,
    duplicates, unknown tools, malformed JSON, or chat control markers. Omitted
    schema requirements are not repaired; authoritative evaluator checks them.
    """
    if not isinstance(text,str) or len(text)>max_chars or '\x00' in text:
        raise ValueError('invalid or oversized native response')
    text=text.strip()
    for marker in _EOS:
        if text.endswith(marker):
            text=text[:-len(marker)].rstrip()
            break
    if '<| ' in text or '<|' in text or '<think>' in text or '</think>' in text or '<tool_response' in text or '</tool_response' in text:
        raise ValueError('unexpected chat control marker')
    if '<tool_call>' not in text:
        if any(m in text for m in _MARKERS): raise ValueError('malformed native control marker')
        return {'role':'assistant','content':text,'tool_calls':[]}
    specs={}
    for item in tools:
        spec=item.get('function',item)
        name=spec['name']
        if name in specs: raise ValueError('duplicate advertised tool')
        specs[name]=spec.get('parameters') or {}
    pos=text.index('<tool_call>');prefix=text[:pos].strip()
    if any(m in prefix for m in _MARKERS): raise ValueError('invalid tool-call prefix')
    calls=[]
    while pos<len(text):
        if len(calls)>=max_calls: raise ValueError('tool call count limit exceeded')
        block=_BLOCK.match(text,pos)
        if not block: raise ValueError('malformed call or unsupported trailing text')
        name,body=block.groups()
        if name not in specs: raise ValueError('unknown tool name')
        props=specs[name].get('properties',{}) or {}
        body=body.strip();idx=0;args={}
        while idx<len(body):
            param=_PARAM.match(body,idx)
            if not param: raise ValueError('malformed parameter')
            k,raw=param.groups()
            if k in args: raise ValueError('duplicate argument')
            if k not in props: raise ValueError('unknown argument')
            if any(m in raw for m in _MARKERS): raise ValueError('nested native marker in argument')
            args[k]=_typed(raw,props[k]);idx=param.end()
            while idx<len(body) and body[idx].isspace(): idx+=1
        calls.append({'type':'function','function':{'name':name,'arguments':args}})
        pos=block.end()
        while pos<len(text) and text[pos].isspace(): pos+=1
    return {'role':'assistant','content':prefix,'tool_calls':calls}
