# Agentic Data Factory · Agent 能力后训练实验工厂

面向开源大语言模型的**工具调用数据生成、轨迹回放验证、监督微调（SFT）、强化学习（GRPO）与能力评测**研究项目。它将“数据生成—可执行模拟环境—可验证轨迹—后训练—独立评测”连接起来，重点研究 Agent 的多步工具使用、错误处理、并行调用和通用能力回归。

这是可复现的研究原型，不是生产工具执行平台，也不是通用大模型排行榜。默认 CPU 流程不需要 API 密钥、GPU 或网络连接；GPU 训练只加载使用方自行准备、有相应训练权利的本地模型与数据。

## 实验亮点

| 评测 | 原始模型 | SFT | SFT + RL |
|---|---:|---:|---:|
| Qwen 27B 原生 BF16 企业模拟60题 | 7/60（11.67%） | 45/60（75.00%） | 46/60（76.67%） |
| 扩规模模型办公模拟80题 | 3/80（3.75%） | 62/80（77.50%） | 63/80（78.75%） |
| τ² 多轮40题（旧 Adapter） | 28/40（70.00%） | 32/40（80.00%） | 29/40（72.50%） |

同一组 BFCL V4 固定711条良性静态 Python AST 评测：

| 模型 | 通过数 | 准确率 |
|---|---:|---:|
| 原始 BF16 | 614/711 | 86.36% |
| 早期 SFT / RL | 564/711 / 522/711 | 79.32% / 73.42% |
| 扩规模 SFT / RL | 612/711 / 610/711 | 86.08% / 85.79% |
| **独立开放 Teacher 静态 SFT** | **631/711** | **88.75%** |

上述结果来自不同阶段的实际实验。独立公开 Gemma Teacher 静态 SFT 使用38条轨迹、111个监督回合，固定留出 NLL 由0.3412降至0.1576，但4条下一步工具调用精确匹配由4/4降至3/4。**不能将静态拟合、训练 reward 或固定 BFCL 子集得分写成真实多轮任务成功率，也不能写成官方完整榜单成绩。**

完整的各阶段训练量、评测、失败与局限见 [实验报告](docs/EXPERIMENTS.md)。

## 项目架构

```text
版本化合成任务 / 独立授权公开数据
                 │
                 ▼
        隔离的模拟工具环境
                 │
    参考策略 / 获授权的开放模型
                 │
                 ▼
      轨迹回放、结构校验、来源审计
                 │
       ┌─────────┴─────────┐
       ▼                   ▼
     SFT 数据           独立训练 RL 池
       │                   │
       └────► LoRA SFT ───► GRPO
                              │
                    冻结候选模型
                              │
                隔离的独立测试/报告
```

- **确定性数据工厂**：固定随机种子、可恢复 SQLite 队列、train/dev/test 隔离、原子导出与 SHA-256 清单。
- **真实模拟回放**：模型提出调用，执行器返回模拟工具观察并重放验证；不根据模型自述判定任务成功。工具不连接真实业务、系统命令或生产账号。
- **原生模板后训练**：Qwen native tool-call 格式、Assistant-only loss、LoRA、梯度检查点、显存和有限运行预算。
- **分组 RL**：旧策略 token logprob、group advantage、ratio clipping、固定 reference KL、行为概率一致性门禁；早期 GRPO-style pilot 与正式 clipped GRPO 分开记录。
- **独立评测**：内部合成任务、固定安全 BFCL 子集及本地 τ² 流程；公开基准只用于评估，不进入训练任务池、标签或奖励。
- **数据来源治理**：区分真实模拟回放、外部静态轨迹、参考策略及模型生成结果。外部素材的上游许可与生成来源必须单独核对，不提取受保护的内部推理。

## 快速开始（CPU，无需 GPU）

环境：Python 3.10+。核心数据工厂和模拟器使用 Python 标准库，可以直接运行。

```bash
git clone https://github.com/YichengQiao/agentic-data-factory.git
cd agentic-data-factory
python3 -m agentic_factory all --run-dir runs/demo --train 120 --dev 12 --test 12 --seed 20261208
python3 -m agentic_factory audit --run-dir runs/demo
python3 -m agentic_factory.report --run-dir runs/demo
python3 -m unittest discover -s tests -v
```

发布前在不包含历史数据、权重的独立副本上执行过上述类别的 CPU 验证：120 train + 12 dev + 12 test，共144个参考任务全部通过回放；单测总数267，238通过、29项因可选 PyTorch/本地模型/外部基准素材未安装或下载而跳过，0失败。参考任务通过率是**程序验证结果**，不是 Student 模型的测评分数。

可选安装：

```bash
python3 -m pip install -e .
# 需要使用公开模型/数据下载辅助脚本时
python3 -m pip install -e '.[fetch]'
```

输出全部位于 `runs/demo/`，不会随代码提交。`quality-report.html` 可在本地浏览；私有 RL 环境文件不得直接作为模型 prompt。

## GPU 后训练与评测

详见 [训练及复现指南](docs/REPRODUCING.md)。先完成 CPU 数据验证，再自行准备具有训练权利的模型和训练数据、按本机 CUDA 栈安装兼容依赖，确保 GPU 确实已获得使用权限。建议先运行小模型有界 smoke，而不是直接进行 27B 大规模训练。历史实际运行过 4×A100 40GB 的 27B BF16 LoRA 训练；不是最低显存要求或适用于所有配置的承诺。

项目中保留了历史版本实验的辅助脚本。部分脚本依赖特定阶段生成的数据、权重或清单；仓库不对这些本地历史资产提供下载，也不承诺一个命令重跑全部历史评测。

## 目录结构

```text
agentic-data-factory/
├── agentic_factory/          # 数据工厂、模拟环境、回放、奖励、数据转换、解析器
├── scripts/                  # 本地 SFT/RL、可选公开数据导入、独立评测
├── tests/                    # CPU 单测及显式可选模型/基准测试
├── docs/
│   ├── EXPERIMENTS.md         # 脱敏聚合实测报告
│   └── REPRODUCING.md         # 使用说明、依赖和复现边界
├── README.md                # 中文项目入口（本文件）
├── LICENSE
├── THIRD_PARTY_NOTICES.md
└── pyproject.toml
```

## 许可、数据和安全

本仓库首发仅包含本项目研究实现、测试和脱敏聚合结果，代码采用 [Apache-2.0](LICENSE)，第三方来源见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。各数据、权重、基准、派生 Adapter 具有各自的许可和权利边界，本项目代码许可不自动覆盖它们。本仓库**不分发**原始训练或基准数据、逐题答案、模型权重、LoRA Adapter、历史运行日志、账号、私有部署配置或任何生产数据。

模型训练和工具操作应限于有明确权利的本地、隔离、良性环境；不用于攻击、未经授权的真实工具执行、受保护内部推理提取或绕过服务限制。欢迎提交有关数据校验、可移植性、测试覆盖、训练稳定性和评测可重复性的 Issue 与 Pull Request。
