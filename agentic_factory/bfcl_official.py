"""Pin and invoke the official BFCL V4 Python AST scorer without external execution.

Only code from the release with the independently published SHA-256 is loaded.
The small dependency bridge intentionally exposes no API clients, tool
implementations, Java/JS conversion, or dynamic execution of model text.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import re
import types
from pathlib import Path
from zipfile import ZipFile

VERSION = "2025.12.17"
COMMIT = "f7cf7359b7ac615a0b294831c5ba2bc95ee4a000"
WHEEL = "bfcl_eval-2025.12.17-py3-none-any.whl"
WHEEL_SHA256 = "8555bc9407a56682ceb7d969e87eb724f6b679deb0ef05114d9c6e786406b103"
SOURCE_URL = "https://pypi.org/project/bfcl-eval/2025.12.17/#files"
CHECKER_MODEL = "qwen3.6-27b-local-fc"
CATEGORIES = ("simple_python", "multiple", "parallel", "parallel_multiple")
FILES = {
    "enums": "bfcl_eval/constants/enums.py",
    "types": "bfcl_eval/constants/type_mappings.py",
    "checker": "bfcl_eval/eval_checker/ast_eval/ast_checker.py",
    "converter": "bfcl_eval/model_handler/utils.py",
}


def sha256(path: Path) -> str:
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hash_stream(file)


def hash_stream(file):
    digest = hashlib.sha256()
    for block in iter(lambda: file.read(1 << 20), b""):
        digest.update(block)
    return digest.hexdigest()


def release(path: Path) -> ZipFile:
    if sha256(path) != WHEEL_SHA256:
        raise ValueError("BFCL official wheel SHA mismatch")
    return ZipFile(path)


def json_lines(data):
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def source_rows(wheel: Path, category: str):
    if category not in CATEGORIES:
        raise ValueError("only pinned static Python AST categories are supported")
    with release(wheel) as z:
        name = f"BFCL_v4_{category}.json"
        questions = json_lines(z.read("bfcl_eval/data/" + name))
        answers = json_lines(z.read("bfcl_eval/data/possible_answer/" + name))
    amap = {r["id"]: r["ground_truth"] for r in answers}
    if len(amap) != len(answers) or {r["id"] for r in questions} != set(amap):
        raise ValueError("upstream question/answer ID mismatch")
    return questions, amap


def _unsupported(*args, **kwargs):
    raise ValueError("non-Python BFCL scoring is disabled in this evaluator")


def official_functions(wheel: Path):
    """Use unmodified original function bodies, leaving unrelated imports inert.

    The pinned checker imports the entire cloud model registry just to access the
    underscore_to_dot flag; this evaluator uses the exact official OpenAI
    schema converter's underscore rule. The two foreign-language conversion
    functions are deliberately unavailable, and only Language.PYTHON is used.
    No tool implementation or model-generated source is executed.
    """
    with release(wheel) as z:
        src = {name:z.read(path) for name,path in FILES.items()}
    enum_ns = {"__name__":"bfcl_official_enums"}
    exec(compile(src["enums"], FILES["enums"], "exec"), enum_ns)
    types_ns = {"__name__":"bfcl_official_types"}
    exec(compile(src["types"], FILES["types"], "exec"), types_ns)
    common = {"re":re, "copy":copy, **enum_ns, **types_ns}
    checker = ast.parse(src["checker"], FILES["checker"])
    # All checker constants/functions are original; only imports omitted.
    checker.body = [node for node in checker.body if not isinstance(node, (ast.Import, ast.ImportFrom))]
    checker_ns = {**common,
        "MODEL_CONFIG_MAPPING": {CHECKER_MODEL: types.SimpleNamespace(underscore_to_dot=True)},
        "java_type_converter":_unsupported, "js_type_converter":_unsupported}
    exec(compile(checker, FILES["checker"], "exec"), checker_ns)
    converter = ast.parse(src["converter"], FILES["converter"])
    converter.body = [node for node in converter.body if isinstance(node, ast.FunctionDef) and node.name in ("_cast_to_openai_type", "convert_to_tool")]
    if {node.name for node in converter.body} != {"_cast_to_openai_type", "convert_to_tool"}:
        raise ValueError("unexpected official converter source")
    converter_ns = dict(common)
    exec(compile(converter, FILES["converter"], "exec"), converter_ns)
    hashes = {path:hashlib.sha256(src[name]).hexdigest() for name,path in FILES.items()}
    return types.SimpleNamespace(
        ast_checker=checker_ns["ast_checker"],
        convert_to_tool=converter_ns["convert_to_tool"],
        language=enum_ns["Language"].PYTHON,
        model_style=enum_ns["ModelStyle"].OPENAI_COMPLETIONS,
        mapping=types_ns["GORILLA_TO_OPENAPI"],
        source_hashes=hashes,
    )


def native_tools(official, functions):
    tools = official.convert_to_tool(functions, official.mapping, official.model_style)
    if not isinstance(tools,list) or len(tools) != len(functions):
        raise ValueError("upstream tool converter returned unexpected count")
    names = [t["function"]["name"] for t in tools]
    if len(set(names)) != len(names):
        raise ValueError("duplicate normalized native tool names")
    return tools


def score_calls(official, category, functions, ground_truth, tool_calls):
    if category not in CATEGORIES:
        raise ValueError("unknown/disallowed AST category")
    outputs = []
    for call in tool_calls:
        fn = call["function"]
        args = fn["arguments"]
        if not isinstance(args, dict):
            raise ValueError("tool arguments must be a typed dictionary")
        outputs.append({fn["name"]:args})
    if not outputs:
        return {"valid":False,"error_type":"no_tool_call"}
    # Official AST checker mutates some nested values; avoid mutating persisted
    # inputs or predictions. Original BFCL ground_truth alternatives unchanged.
    return official.ast_checker(copy.deepcopy(functions), copy.deepcopy(outputs),
        copy.deepcopy(ground_truth), official.language, category, CHECKER_MODEL)
