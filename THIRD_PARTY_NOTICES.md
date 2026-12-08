# 第三方来源及许可说明

本项目原创代码使用根目录 Apache-2.0 许可。外部模型、数据及基准素材由使用者按上游许可独立获得，不随本仓库分发。以下列出代码中引用的上游来源，具体版本以脚本中的固定校验及上游声明为准；不要将代码许可适用于未获明确授权的模型、输出、数据或评测资产。

| 上游项目/数据 | 项目用途与版本 | 来源及许可 |
|---|---|---|
| Qwen/Qwen3.5-2B、Qwen/Qwen3.6-27B、Qwen/Qwen3.8-27B | 公开模型；本地实验所用基础模型及 Teacher 上游 | [Qwen 官方模型仓库](https://huggingface.co/Qwen)；相应模型卡和许可文件 |
| cyankiwi/Qwen3.6-27B-AWQ-INT4、cyankiwi/Qwen3.8-27B-AWQ-INT4 | 社区量化版本，本地推理和实验 | [cyankiwi 模型发布方](https://huggingface.co/cyankiwi)；分别核验量化派生权重许可 |
| BFCL V4 | 2025.12.17 公共评分包；只加载固定 hash 的官方评分逻辑，不打包原题、gold或wheel | [官方代码](https://github.com/ShishirPatil/gorilla)、[Apache-2.0](https://github.com/ShishirPatil/gorilla/blob/f7cf7359b7ac615a0b294831c5ba2bc95ee4a000/LICENSE)、[发布包](https://pypi.org/project/bfcl-eval/2025.12.17/) |
| τ²-bench | v0.2.0 `f8de30c298689cbe0117d76a378e7315a17e5bd8`，本地 mock/航空/零售评测桥接 | [Sierra Research 官方仓库](https://github.com/sierra-research/tau2-bench)，MIT；下方保留通知 |
| NVIDIA Nemotron-SFT-Agentic-v4 | 可选独立获取的静态 SFT 候选；本轮主训练未用。来源涉及 NVIDIA Nemotron-Personas-USA | [数据卡](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Agentic-v4)、[OpenMDW-1.1](https://openmdw.ai/license/1-1/)、[Personas CC BY 4.0](https://huggingface.co/datasets/nvidia/Nemotron-Personas-USA)；再分发需遵循实际适用通知 |
| qgallouedec/tool-calls-mini | 固定 `bd4039441db9074ac4e5621c6ebdd77726e878ef`；可选静态导入，导入器包含少量来自发布者的工具描述用以精确范围约束 | [数据卡](https://huggingface.co/datasets/qgallouedec/tool-calls-mini)，Apache-2.0；保留该项目署名及根目录 Apache-2.0 文本 |
| glouriousgautam/lilm1-tool-teacher-corpora | `gemma-26b-a4b-calendar`；外部合成静态轨迹，publisher声明 Gemma Teacher，另有Gemini审计配置；上游完整 lineage 未独立复核 | [数据卡](https://huggingface.co/datasets/glouriousgautam/lilm1-tool-teacher-corpora)，发布者声明 Apache-2.0；公开行与固定原始文件的实际绑定情况见实验报告 |

CUDA、PyTorch、Transformers、PEFT、Accelerate、vLLM、Safetensors、Requests 等依赖按各自许可证获取，不作为本项目分发内容。外部资产的结构通过或静态质量审查不证明数据完全正确、生成过程完全独立或可再次分发。

## τ²-bench MIT 通知

`scripts/evaluate_tau2_local.py` 的可选 mock smoke 示例引用了上游 mock 流程的少量初始化示例参数，适用以下原始 MIT 通知。

```text
MIT License

Copyright (c) 2025 Sierra Research

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

```
