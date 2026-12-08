"""CPU-only checks of the optional AWQ-LoRA smoke/collector guards."""
from __future__ import annotations
import copy
import json
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from agentic_factory.environment_v3 import VERSION, TOOLS
from agentic_factory.teacher_collection import BackendFailure
from scripts.teacher_vllm_awq_lora import (
    logical_target_shapes, validate_v3_tasks, validate_v3_tools,
    parse_actual_output, verify_runtime_config, engine_kwargs, run,
)


def config_fixture():
    return {"model_type":"qwen3_5","architectures":["Qwen3_5ForConditionalGeneration"],
            "text_config":{"hidden_size":5120,"intermediate_size":17408,"num_hidden_layers":64,
           "num_attention_heads":24,"num_key_value_heads":4,"head_dim":256,"attn_output_gate":True,
           "dtype":"bfloat16","layer_types":(["linear_attention"]*3+["full_attention"])*16},
            "quantization_config":{"quant_method":"compressed-tensors","format":"pack-quantized",
            "quantization_status":"compressed","ignore":[],
            "config_groups":{"group_0":{"targets":["Linear"],"format":"pack-quantized",
            "input_activations":None,"output_activations":None,
            "weights":{"type":"int","num_bits":4,"strategy":"group","symmetric":False,
            "group_size":32,"dynamic":False,"actorder":None}}}}}


class FakeTokenizer:
    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        assert not skip_special_tokens and not clean_up_tokenization_spaces
        return bytes(ids).decode()


class AwqTests(unittest.TestCase):
    def test_config_geometry_and_scheme_guards(self):
        cfg=config_fixture()
        t=logical_target_shapes(cfg)
        self.assertEqual(len(t),240)
        self.assertEqual(t["model.language_model.layers.3.self_attn.q_proj.weight"],(12288,5120))
        self.assertEqual(t["model.language_model.layers.3.self_attn.v_proj.weight"],(1024,5120))
        for key,val in (("symmetric",True),("group_size",128),("num_bits",8),("dynamic",True)):
            altered=copy.deepcopy(cfg)
            altered["quantization_config"]["config_groups"]["group_0"]["weights"][key]=val
            with self.assertRaises(ValueError):logical_target_shapes(altered)
        cfg["quantization_config"]["quant_method"]="awq"
        with self.assertRaises(ValueError):logical_target_shapes(cfg)

    def test_only_read_only_exact_v3_train_scope(self):
        tools=[TOOLS["get_meeting_request"]]
        validate_v3_tools(tools)
        bad=copy.deepcopy(tools);bad[0]["function"]["name"]="nonexistent"
        with self.assertRaises(ValueError):validate_v3_tools(bad)
        bad=copy.deepcopy(tools);bad[0]["function"]["description"]="modified"
        with self.assertRaises(ValueError):validate_v3_tools(bad)
        task={"split":"train","environment_version":VERSION,
              "provenance":{"source":VERSION,"synthetic":True},"tool_scope":{},"tools":tools}
        validate_v3_tasks([task])
        for field,value in (("split","test"),("tool_scope",{"write":True}),("environment_version","old")):
            with self.assertRaises(ValueError):validate_v3_tasks([{**task,field:value}])

    def test_actual_output_metadata_required(self):
        adapter=SimpleNamespace(lora_name="teacher",lora_int_id=1,lora_path="/tmp/teacher")
        text='<tool_call><function=get_meeting_request><parameter=request_id>FICTION-A1</parameter></function></tool_call>'
        completion=SimpleNamespace(token_ids=list(text.encode()),finish_reason="stop",stop_reason=None,lora_request=adapter)
        output=SimpleNamespace(prompt_token_ids=[1,2,3],finished=True,outputs=[completion],lora_request=adapter)
        p={"prompt_token_ids":[1,2,3]}
        call=lambda:parse_actual_output(output,p,[TOOLS["get_meeting_request"]],FakeTokenizer(),[999],adapter,512)
        parsed,info=call()
        self.assertEqual(parsed["tool_calls"][0]["function"]["name"],"get_meeting_request")
        self.assertEqual(info["generated_tokens"],len(text))
        self.assertTrue(info["parse_ok"])
        completion.finish_reason="length";bad,info=call()
        self.assertEqual(bad,BackendFailure("policy"));self.assertFalse(info["parse_ok"])
        completion.finish_reason="stop";completion.lora_request=None;output.lora_request=None
        with self.assertRaises(RuntimeError):call()
        output.lora_request=adapter;output.prompt_token_ids=[9]
        with self.assertRaises(RuntimeError):call()

    def test_engine_config_no_ordinary_awq_or_hf_fallback(self):
        a=SimpleNamespace(model_dir=Path("/tmp/model"),gpu_memory_utilization=.85,batch_size=8,seed=10)
        kw=engine_kwargs(a);self.assertEqual(kw["quantization"],"compressed-tensors")
        self.assertEqual(kw["model_impl"],"vllm")
        self.assertTrue(kw["language_model_only"] and kw["enable_lora"] and kw["enforce_eager"])
        self.assertEqual(kw["tensor_parallel_size"],2)
        c=SimpleNamespace(model_config=SimpleNamespace(quantization="compressed-tensors",
             model_impl="vllm",dtype="torch.bfloat16"),lora_config=SimpleNamespace(
             lora_dtype="torch.bfloat16",max_lora_rank=16),quant_config=object())
        engine=SimpleNamespace(llm_engine=SimpleNamespace(vllm_config=c))
        self.assertEqual(verify_runtime_config(engine)["quantization"],"compressed-tensors")
        c.model_config.quantization=None
        with self.assertRaises(RuntimeError):verify_runtime_config(engine)

    def test_smoke_only_has_no_task_read_or_collection(self):
        with TemporaryDirectory() as d:
            a=SimpleNamespace(backend="vllm",adapter_dir=Path("/tmp/pinned"),model_dir=Path("/tmp/model"),
              tp=2,max_model_len=4096,temperature=0,thinking=False,enforce_eager=True,batch_size=8,
              max_tokens=512,gpu_memory_utilization=.85,tasks_file=None,vllm_awq_lora_smoke_only=True,
              output_dir=Path(d)/"out",budget_seconds=60,seed=1)
            class MockBackend:
                runtime={"fake_cpu_test":True};load_seconds=0
                def __init__(self,a):pass
                def stats(self):return {"fake_cpu_test":True}
                def __call__(self,requests,deadline):
                    self.last_rows=[{"fake_cpu_test":True} for _ in requests]
                    return [{"role":"assistant","content":"{}"} for _ in requests]
            # This is an intentionally mocked guard test, not evidence of actual generation.
            with patch.dict("os.environ",{"CUDA_VISIBLE_DEVICES":"5,6"}), \
                 patch("scripts.teacher_vllm_awq_lora.signal.signal"), \
                 patch("scripts.teacher_vllm_awq_lora.audit_teacher",return_value={"mock_cpu":True}), \
                 patch("scripts.teacher_vllm_awq_lora.AwqLoraBackend",MockBackend), \
                 patch("scripts.teacher_vllm_awq_lora.read_jsonl") as read, \
                 patch("scripts.teacher_vllm_awq_lora.collect_teacher") as collect:
                self.assertEqual(run(a),0)
                read.assert_not_called();collect.assert_not_called()

    def test_failed_smoke_gates_all_actual_collection(self):
        with TemporaryDirectory() as d:
            a=SimpleNamespace(backend="vllm",adapter_dir=Path("/tmp/pinned"),model_dir=Path("/tmp/model"),
              tp=2,max_model_len=4096,temperature=0,thinking=False,enforce_eager=True,batch_size=8,
              max_tokens=512,gpu_memory_utilization=.85,tasks_file=Path("/tmp/train"),vllm_awq_lora_smoke_only=False,
              output_dir=Path(d)/"out",budget_seconds=60,seed=1)
            class FailedMockBackend:
                runtime={"fake_cpu_test":True};load_seconds=0
                def __init__(self,a):pass
                def stats(self):return {"fake_cpu_test":True}
                def __call__(self,requests,deadline):
                    self.last_rows=[]
                    return [BackendFailure("infrastructure") for _ in requests]
            task={"split":"train","environment_version":VERSION,
                  "provenance":{"source":VERSION,"synthetic":True},"tool_scope":{},
                  "tools":[TOOLS["get_meeting_request"]]}
            with patch.dict("os.environ",{"CUDA_VISIBLE_DEVICES":"5,6"}), \
                 patch("scripts.teacher_vllm_awq_lora.signal.signal"), \
                 patch("scripts.teacher_vllm_awq_lora.audit_teacher",return_value={"mock_cpu":True}), \
                 patch("scripts.teacher_vllm_awq_lora.AwqLoraBackend",FailedMockBackend), \
                 patch("scripts.teacher_vllm_awq_lora.read_jsonl",return_value=[task]), \
                 patch("scripts.teacher_vllm_awq_lora.collect_teacher") as collect:
                self.assertEqual(run(a),2)
                collect.assert_not_called()
                report=json.loads(next(a.output_dir.glob("vllm-awq-lora-preflight-*.json")).read_text())
                self.assertEqual(report["status"],"failed")
                self.assertFalse(report["actual_gpu_smoke_completed"])


if __name__=="__main__":unittest.main()
