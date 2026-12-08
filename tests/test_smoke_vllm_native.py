"""CPU-only tests of the new smoke's guards (no GPU, vLLM or benchmark data)."""
from __future__ import annotations
from pathlib import Path
from types import SimpleNamespace
import json
import tempfile
import unittest

from agentic_factory.environment_v3 import TOOLS
from scripts.smoke_vllm_native import (
    LORA_TARGETS, audit_lora_config, digest, engine_kwargs, fixtures,
    prepare_prompts, summarize_outputs,
)


class FakeTokenizer:
    def apply_chat_template(self, messages, *, tools, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and add_generation_prompt and not enable_thinking
        return messages[0]["content"] + "|" + ",".join(t["function"]["name"] for t in tools)

    def __call__(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return {"input_ids": list(text.encode("utf-8"))}

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        assert not skip_special_tokens and not clean_up_tokenization_spaces
        return bytes(ids).decode("utf-8")


def request_output(i, prompt_ids, text, *, lora=None, finish="stop"):
    tokens = list(text.encode("utf-8"))
    comp = SimpleNamespace(token_ids=tokens, finish_reason=finish, stop_reason=None,
                           lora_request=lora)
    return SimpleNamespace(prompt_token_ids=prompt_ids, request_id=str(i), finished=True,
                           outputs=[comp], lora_request=lora)


class SmokeNativeTests(unittest.TestCase):
    def setUp(self):
        self.rows = fixtures()
        self.tokenizer = FakeTokenizer()
        self.prompts = prepare_prompts(self.tokenizer,self.rows)

    def test_fixture_frozen_train_only(self):
        self.assertEqual(len(self.rows), 8)
        self.assertEqual(digest(self.rows), "6b0605733ade98345078f1c49274dbea619e07f282844c41879cee2abb3cce12")
        self.assertEqual(len({r["id"] for r in self.rows}),8)
        self.assertEqual({r["family"] for r in self.rows},{"calendar","budget","policy","project"})
        for r in self.rows:
            self.assertEqual(set(r),{"id","split","family","messages","tools"})
            self.assertEqual(r["split"],"train")
            self.assertEqual(len(r["messages"]),1)
            self.assertEqual(r["messages"][0]["role"],"user")
            self.assertTrue(all(t == TOOLS[t["function"]["name"]] for t in r["tools"]))

    def test_expected_generation_and_strict_native_parse(self):
        good = '<tool_call><function=get_meeting_request><parameter=request_id>SMOKE-MEET-A41</parameter></function></tool_call>'
        texts = [good] + ['{"ok":true}']*6 + ['<think>unexpected</think>{"ok":true}']
        lora = SimpleNamespace(lora_name="sft", lora_int_id=1,lora_path="/tmp/sft")
        out = [request_output(i,p["prompt_token_ids"],text,lora=lora) for i,(p,text) in enumerate(zip(self.prompts,texts))]
        r = summarize_outputs(self.rows,self.prompts,out,self.tokenizer,lora,[1000])
        self.assertEqual(sum(x["parse_ok"] for x in r),7)
        self.assertEqual(r[0]["native_kind"],"tool_call")
        self.assertEqual(r[1]["native_kind"],"json_final")
        self.assertEqual(r[0]["generated_tokens"],len(good))
        self.assertTrue(all(x["lora_acknowledged"] for x in r))
        self.assertNotIn("parsed_public_message",r[-1])

    def test_length_limit_is_not_labeled_finished_stop(self):
        out = [request_output(i,p["prompt_token_ids"],'{"ok":true}',finish="length") for i,p in enumerate(self.prompts)]
        r = summarize_outputs(self.rows,self.prompts,out,self.tokenizer,None,[1000])
        self.assertTrue(all(x["completion_status"]=="length_limit" and x["parse_ok"] for x in r))

    def test_lora_metadata_missing_mismatch(self):
        lora = SimpleNamespace(lora_name="sft",lora_int_id=1,lora_path="/tmp/sft")
        other = SimpleNamespace(lora_name="other",lora_int_id=2,lora_path="/tmp/rl")
        out = [request_output(i,p["prompt_token_ids"],'{"ok":true}',lora=other if i==0 else None) for i,p in enumerate(self.prompts)]
        self.assertFalse(any(x["lora_acknowledged"] for x in summarize_outputs(self.rows,self.prompts,out,self.tokenizer,lora,[1000])))
        self.assertFalse(summarize_outputs(self.rows,self.prompts,out,self.tokenizer,None,[1000])[0]["lora_acknowledged"])

    def test_cardinality_prompt_ids_and_phase_bounds(self):
        out = [request_output(i,p["prompt_token_ids"],'{"ok":true}') for i,p in enumerate(self.prompts)]
        with self.assertRaises(RuntimeError):
            summarize_outputs(self.rows,self.prompts,out[:-1],self.tokenizer,None,[1000])
        out[0].prompt_token_ids=[1,2,3]
        with self.assertRaises(RuntimeError):
            summarize_outputs(self.rows,self.prompts,out,self.tokenizer,None,[1000])
        self.rows[0]["split"]="test"
        with self.assertRaises(ValueError):
            prepare_prompts(self.tokenizer,self.rows)

    def test_engine_flags(self):
        base=engine_kwargs(Path("/tmp/base"),use_lora=False,memory_fraction=.90)
        self.assertEqual(base["tensor_parallel_size"],2)
        self.assertEqual(base["max_model_len"],4096)
        self.assertFalse(base["trust_remote_code"])
        self.assertFalse(base["enable_lora"])
        self.assertEqual(base["model_impl"],"vllm")
        self.assertTrue(base["enforce_eager"])
        self.assertTrue(base["language_model_only"])
        self.assertNotIn("lora_dtype",base)
        adapter=engine_kwargs(Path("/tmp/base"),use_lora=True,memory_fraction=.90)
        self.assertEqual(adapter["max_lora_rank"],16)
        self.assertEqual(adapter["lora_dtype"],"bfloat16")

    def test_lora_shape_and_plain_peft_contract(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);cfg={"peft_type":"LORA","task_type":"CAUSAL_LM","r":16,"lora_alpha":32,
                           "target_modules":sorted(LORA_TARGETS),"bias":"none","inference_mode":True,
                           "lora_dropout":0}
            (p/"adapter_config.json").write_text(json.dumps(cfg))
            targets={"model.language_model.layers.3."+("self_attn" if t in {"q_proj","v_proj","o_proj"} else "mlp")+"."+t+".weight":(32,64) for t in LORA_TARGETS}
            headers={}
            for key,(output,input_dim) in targets.items():
                for side,shape in (("A",[16,input_dim]),("B",[output,16])):
                    k="base_model.model."+key[:-len(".weight")]+".lora_"+side+".weight"
                    headers[k]={"dtype":"F32","shape":shape}
            def write_head():
                b=json.dumps(headers).encode()
                (p/"adapter_model.safetensors").write_bytes(len(b).to_bytes(8,"little")+b)
            write_head()
            self.assertEqual(audit_lora_config(p,targets)["target_pairs"],6)
            first=next(iter(headers))
            orig=headers[first]["shape"];headers[first]["shape"]=[8,8];write_head()
            with self.assertRaises(ValueError): audit_lora_config(p,targets)
            headers[first]["shape"]=orig;write_head()
            cfg["use_dora"]=True;(p/"adapter_config.json").write_text(json.dumps(cfg))
            with self.assertRaises(ValueError): audit_lora_config(p,targets)


if __name__=="__main__":
    unittest.main()
