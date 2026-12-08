# 训练及复现指南

## 1. CPU 数据流程（默认）

核心 Python 包无需网络服务。运行环境 Python 3.10+，从仓库根目录执行：

```bash
python3 -m agentic_factory all --run-dir runs/demo --train 120 --dev 12 --test 12 --seed 20261208
python3 -m agentic_factory status --run-dir runs/demo
python3 -m agentic_factory audit --run-dir runs/demo
python3 -m agentic_factory.report --run-dir runs/demo
python3 -m unittest discover -s tests -v
```

使用同一目录、seed、split 数量可继续未完成的队列。请勿让多个进程同时写同一 SQLite 数据库，建议在本地文件系统运行并在关闭数据库后归档。`exports/manifest.json` 绑定数据文件。`sft_train.jsonl` 为训练轨迹，`sft_dev.jsonl` 和 `sft_test.jsonl` 仅用于相应验证；`rl_private_*.jsonl` 含验证/环境私有字段。模型输入应经程序转换为公开 prompt/tool schema，不能直接使用完整私有任务。

```bash
python3 -m agentic_factory.profile inspect \
  --sft runs/demo/exports/sft_train.jsonl runs/demo/exports/sft_dev.jsonl runs/demo/exports/sft_test.jsonl \
  --rl runs/demo/exports/rl_private_train.jsonl runs/demo/exports/rl_private_dev.jsonl runs/demo/exports/rl_private_test.jsonl
python3 -m agentic_factory.profile convert --format trl --split train \
  --input runs/demo/exports/sft_train.jsonl --output runs/demo/trl-train.jsonl
```

导出支持 `trl`、`swift` 等模式，实际参数以 `--help` 为准。参考轨迹通过独立回放不意味着任何语言模型能完成该任务。

## 2. GPU 依赖（显式可选）

不安装 GPU 依赖也能使用 CPU 数据工厂。在隔离虚拟环境安装与硬件 CUDA/驱动兼容的 PyTorch、Transformers、PEFT、Accelerate、Safetensors；原生模板渲染需兼容 Jinja2。公开下载辅助脚本需要 `requests`（`pip install -e '.[fetch]'`）。训练曾使用 torch 2.9.1+cu128、Transformers 5.8.0、PEFT 0.19.1、Accelerate 1.15.0；另有独立 vLLM 0.23.0 推理环境的实测记录。不同模型、软件版本和 CUDA 架构需要重新验证。不要在现有生产环境中覆盖依赖。

模型目录由使用者提供，只接受来源明确、适用许可与完整校验的本地 checkpoint。原始实验模型为 Qwen/Qwen3.6-27B 原生 BF16（见实验报告版本），早期 2B 使用 Qwen/Qwen3.5-2B。INT4 权重解压后 BF16 运算不能消除量化误差；原生 BF16 LoRA 和 QLoRA 不等价。

```bash
python3 scripts/fetch_official_checkpoint.py --help
python3 scripts/fetch_public_model.py --help
```

下载脚本只访问公开模型发布来源，进行支持的文件哈希验证；不需要把私人 API 凭据、聊天数据或生产接口放进仓库。公共模型/数据版本变化时需严格核验实际许可和格式。不要自动接受远端自定义代码。

## 3. 实验程序入口

可以先查看帮助、离线审计数据/模型，以及在确实授权、空闲的 GPU 上用小规模预算验证。以下只列入口，不默认启动 GPU 或下载大文件：

| 模块 | 入口 |
|---|---|
| 小规模 SFT / 原生模板 | `python3 scripts/qwen_pilot.py --help` |
| 早期 GROUP RL pilot | `python3 scripts/qwen_grpo_pilot.py --help` |
| 原生 BF16 混合 SFT | `python3 scripts/qwen_native_sft.py --help` |
| 原生 clipped GRPO | `python3 scripts/qwen_native_grpo.py --help` |
| 本地授权开放 Teacher | `python3 scripts/collect_open_teacher.py --help` |
| 教师 vLLM | `python3 scripts/teacher_vllm_awq_lora.py --help` |
| 独立公开静态轨迹读取 | `python3 scripts/plan2_calendar_import.py --help` |
| 独立静态 SFT | `python3 scripts/plan2_static_sft.py --help` |
| 本地模型评测 | `python3 scripts/evaluate_local_model.py --help` |

原生 SFT/GRPO 驱动会验证原始权重、数据 manifest、Assistant-only 标签、独立任务分离；部分历史辅助脚本绑定了预期的本地路径和文件哈希，必须重新准备对应资产，不能以伪造清单替代。GRPO 仅使用独立可回放的训练任务池，不能依赖外部静态工具观察假装执行结果。使用明确的显卡可见列表、有限脚本预算和外层 timeout，结束后确认自己的作业退出；不要操作他人的进程。

## 4. 公开外部基准（显式获取，只作评测）

BFCL 实验使用官方 `bfcl-eval==2025.12.17` 的固定良性非实时 Python AST 子集，取样711题。此仓库不打包官方 wheel、问题或答案。使用者应自行阅读上游许可，显式下载官方 wheel 至本地忽略路径。以下生成本项目固定评测资产并执行 CPU audit；不启动模型训练，不执行基准工具。

```bash
mkdir -p runs/public-bfcl/vendor
python3 -m pip download --no-deps --only-binary=:all: bfcl-eval==2025.12.17 -d runs/public-bfcl/vendor
python3 scripts/build_bfcl_v4_safe_eval.py \
  --wheel runs/public-bfcl/vendor/bfcl_eval-2025.12.17-py3-none-any.whl \
  --output-dir runs/public-bfcl/fixed-safe
python3 scripts/evaluate_bfcl_v4_safe.py \
  --plan-dir runs/public-bfcl/fixed-safe \
  --wheel runs/public-bfcl/vendor/bfcl_eval-2025.12.17-py3-none-any.whl \
  --output-dir runs/public-bfcl/audit --audit-only
```

只有哈希匹配的固定官方 wheel 才会通过加载检查。原版 AST checker 在本地执行评分逻辑，工具函数不执行。这里不是完整 BFCL leaderboard 协议，严禁把答案转入训练数据。

τ² 公开实验固定 v0.2.0，航空和零售域20+20题。可用以下辅助脚本获取和准备独立评测素材，详见上游 MIT 许可及其他资产的许可。未提供模型用户模拟器权重或外部 API。使用本地权重、隔离领域检查与有界执行。

```bash
python3 scripts/fetch_tau2_official.py --help
python3 scripts/prepare_tau2_eval.py --help
python3 scripts/evaluate_tau2_local.py --help
```

历史实验所用数据、权重和实际评测分数见 [实验报告](EXPERIMENTS.md)；发布源码不等同于发布所有历史生成产物。缺少可选资产时相关集成测试会 skip，不把 skip 视作已完成模型评测。

## 5. 结果记录原则

- 报告实际样本数、分母、输入/监督 token、optimizer steps、完成 rollout 与任务池大小；不得混淆。
- 结构审计、真实回放、训练 reward、teacher-forced NLL 与独立任务成功率分别记录。
- 对模型、数据、Adapter、协议和任务顺序进行哈希绑定；固定评测不得成为训练标签或奖励。
- 只在独立验证支持时声称泛化提升。公共静态数据不保证可以复现工具执行环境。
