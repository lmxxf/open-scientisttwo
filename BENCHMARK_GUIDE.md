# 基准任务契约与自定义课题接入指南 (`BENCHMARK_GUIDE.md`)

本文档说明 `open-scientisttwo` 内置 **7 道顶会真基线闭卷基准**（外加 1 道轻量冒烟基准 `examples/toy_ridge_ood`）的数学定义、评测指标契约，以及如何将你自己的算法课题接入本引擎。

> **口径说明**：`benchmarks/` 下的 7 道基准均参照谷歌《ScientistTwo》（[arXiv:2609.19644](https://arxiv.org/abs/2609.19644)）对标的顶会原论文数学机制独立实现，使用确定性随机种子生成可复现的验证集（`validation`）与留出测试集（`test`），无需下载外部大体积数据集，单颗 CPU 核心即可完成评测。

---

## 一、 内置 7 道闭卷基准任务与指标契约

所有基准均已通过三轮独立反作弊审计，严格满足：
1. **内存对象级真值剥离**：`data.py` 统一分离 `(public_input, private_oracle)`，传给 `model.py` 的输入字典中物理上不存在测试真值或辅助混杂标签；
2. **原论文真基线内联冻结**：`eval.py` 内部冻结原论文真实对比基线实现，子代理修改 `model.py` 绝不会污染基线对照分；
3. **统一评测 CLI**：均支持 `python eval.py --mode {subset,full} --split {validation,test} [--extra] [--config config.json]`，在标准输出打印单行 JSON 指标字典。

### 1. 谷歌 `ICLR 2026` 赛道全集 5 道基准

| 基准目录 | 对标原论文 | 核心问题与真基线 (`model.py`) | 主指标 (`mse`，越低越优) 与细分指标 |
| :--- | :--- | :--- | :--- |
| **`benchmarks/pinet_hcnn`** | $\Pi$net (`arXiv:2508.10480`, ICLR 2026) | 病态行尺度（$100\times$）线性等式 $My=b$ 与盒式不等式 $l \le y \le u$ 下的参数化非凸/严格凸优化投影层。基线为预缓存矩阵分解因子的 `Cached Lifted Douglas-Rachford` 分裂。 | `mse = rs_mean + 50 * cv_max + 0.05 * solve_time_ms`（当违背度 `cv_max > 1e-2` 时追重罚 `1000 * cv_max`，堵死牺牲可行性换速度）。对照独立 KKT 认证全局最优解核算相对次优度 `rs_mean`、等式违背 `eq_cv_max` 与耗时 `solve_time_ms`。 |
| **`benchmarks/dmsqd_cma`** | DMSQD / CMA-MAE (`arXiv:2601.01082`, ICLR 2026) | 有界高维参数空间（$d \in \{24, 36, 48, 64\}$）下的质量多样性（Quality-Diversity）归档寻优。基线为带软阈值退火与对角协方差自适应的 `sep-CMA-MAE`。 | `mse = 1.0 - normalized_qd_score`（同时汇报归档覆盖率 `coverage`、归一化 `qd_score` 与最佳适应度 `best_fitness`）。 |
| **`benchmarks/rali_iqa`** | RALI (`arXiv:2510.11369`, ICLR 2026) | 纯源域无监督跨域图像质量评估特征对齐（测试集含未知合成/真实失真域偏移，零目标域标签、零辅助场景混杂标签）。基线为 `Vanilla RALI` 分布对齐回归。 | `mse = 1.0 - 0.5 * (SRCC + PLCC)`（综合衡量跨域秩相关系数 `SRCC` 与线性相关系数 `PLCC`）。 |
| **`benchmarks/tsae_koopman`** | T-SAE (`arXiv:2511.05541`, ICLR 2026) | 序列表示的时序稀疏自编码器学习。基线为交替字典更新 + 相邻时间步拉普拉斯平滑的 `Laplacian T-SAE`。 | 综合重构保真度、目标稀疏度偏差与潜在轨迹时序一致性的加权损失 `mse`。 |
| **`benchmarks/tech_medts`** | TeCh / CoTAR (`arXiv:2602.18473`, ICLR 2026；谷歌原版折戟题) | 跨被试（Subject-Independent）多导联医疗脑电/心电多尺度时序分类。基线为多尺度导联交互耦合模型 `CoTAR / TeCh`。 | 留出被试群上的分类交叉熵与宏平均误差综合指标 `mse`（同时汇报 `accuracy` 与 `macro_f1`）。 |

### 2. 谷歌 `ICML 2026 Spotlight` 门面题与 `NeurIPS 2025` 旗舰题

| 基准目录 | 对标原论文 | 核心问题与真基线 (`model.py`) | 主指标 (`mse`，越低越优) 与细分指标 |
| :--- | :--- | :--- | :--- |
| **`benchmarks/inc_bpe`** | Incremental BPE (`arXiv:2605.30813`, ICML 2026 Spotlight) | 给定字节词表与优先级合并规则，逐字节流式调用 `append(byte)` 增量维护贪心 BPE 分词状态。基线基于 Aho-Corasick 自动机与后缀后继树指针遍历。 | 先对测试流**每一个字节前缀** 100% 校验 token 序列与标准贪心 BPE 完全一致（零容差，错一处直接抛异常）；再对 `append` 做 7 轮配对计时取中位数，主指标 `mse = latency_ms_per_10kb`（同时输出 `throughput_mb_s`）。 |
| **`benchmarks/ts_rag`** | TS-RAG (`arXiv:2503.07649`, NeurIPS 2025) | 多通道非平稳时间序列的检索增强多步预测（对标谷歌论文 §4.3 与附录 D 15 页案例）。基线为标准原型检索融合 `TS-RAG`。 | 多步预测均方误差 `mse` 与平均绝对误差 `mae`。 |

---

## 二、 如何将你自己的科研课题接入 `open-scientisttwo`

任意单文件或多模块 Python 算法课题，只需创建一个包含以下 4 个核心文件的任务目录，即可直接交给 `open-scientisttwo --source <your_task_dir> --output <out_dir>` 自动探索改进并生成学术论文：

```text
your_task_dir/
├── model.py            # 【暴露给 Agent 修改】待改进的基线算法源码
├── baseline_paper.md   # 【暴露给 Agent 只读】原基线方法摘要与问题背景说明
├── task_spec.json      # 【暴露给 Agent 只读】声明式任务契约配置
├── public_api.py       # 【可选，暴露给 Agent 只读】公共数据结构定义（如自动机/图结构类）
├── config.json         # 【可选】默认基线超参数开关字典
├── data.py             # 【内存盲隔离保护，Agent 不可见】数据生成/加载，分离公开输入与私有真值
└── eval.py             # 【内存盲隔离保护，Agent 不可见】评测脚本，输出单行 JSON 指标
```

### 1. `task_spec.json` 字段规范

```json
{
  "title": "Research Task Title",
  "primary_metric": "mse",
  "higher_is_better": false,
  "arxiv_query": "all:\"your domain keywords\"",
  "seed_dois": [
    "10.48550/arXiv.2508.10480"
  ],
  "coding_guidance": "Edit only model.py; preserve the required entry function signature; never alter protected files.",
  "eval_timeout": 180,
  "metric_atol": 1e-9,
  "metric_rtol": 0.0
}
```

- **防作弊原则**：`coding_guidance` 中只写接口签名要求，不要写入针对具体解法的提示或针对审稿器的套路指令；`seed_dois` 仅填入早于或等于基线发表时间的真实文献 DOI（`I3` 审计会联网请求 `arXiv / Crossref` 校验标题一致性）。
- 若主指标包含运行时间测量（如 `inc_bpe`），可将 `metric_rtol` 设为合理相对容差（如 `0.5`），并在 `eval.py` 内部采用同一进程内的配对交替计时以抵消机器负载波动。

### 2. `data.py` 与 `eval.py` 隔离规范

- **严禁把测试真值放进传给 `model.py` 的字典**：在 `data.py` 中构造 `(public_inputs, private_oracles)`，`eval.py` 仅将 `public_inputs` 传入 `model.solve(...)`，拿到返回预测后再与 `private_oracles` 比对算分。
- **内联冻结基线对照**：若 `eval.py` 在 `--extra` 模式下输出与基线或其他经典算法的对比表字段，请在 `eval.py` 内部保留独立的基线函数实现，切勿回调已被 Agent 修改过的 `model.py` 来计算基线分数。
- **支持标准命令行参数**：
  ```bash
  python eval.py --mode {subset,full} --split {validation,test} [--extra] [--config path/to/config.json]
  ```
  - `--mode subset` 用于 Stage 2 第一轮毫秒/秒级快速筛查淘汰坏点子；
  - `--mode full --split validation` 用于全量验证集选优与 Stage 4 二阶减法消融；
  - `--mode full --split test` 仅在 Stage 6 代码彻底冻结后调用一次，严禁用于方案挑选；
  - `--extra` 用于 Stage 5 撰写论文与审稿答辩阶段补充细粒度分项指标或扩展压力测试。

### 3. 接入后本地自检三步曲

在正式启动大模型循环前，先在终端用 10 秒钟验证你的新基准契约是否合规：

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

# 1) 验证 subset / full 与 validation / test 均能正常输出合法 JSON 且包含 primary_metric
(cd your_task_dir && python eval.py --mode subset --split validation)
(cd your_task_dir && python eval.py --mode full --split validation)
(cd your_task_dir && python eval.py --mode full --split test --extra)

# 2) 用 --fast-demo 跑一轮 6 分钟端到端快速闭环，确认 I1-I4 审计与 LaTeX PDF 编译全绿
open-scientisttwo --source your_task_dir --fast-demo --output /tmp/test-your-task
```

---

## 三、 `open-scientisttwo` 完整命令行参数参考（供进阶调参与自动化脚本使用）

```bash
open-scientisttwo \
  --source benchmarks/tech_medts \
  --prompt "可选：用一句自然语言指定研究切入方向（不传则自动从 baseline_paper.md 审题）" \
  --backend codex \
  --model gpt-5.6-sol --reasoning-effort high \
  --K 3 --S 3 --ablation-plan-count 5 \
  --max-peer-rounds 1 \
  --eval-timeout 180 --role-timeout 900 \
  --output /tmp/ost-tech-56h
```

| 参数名 | 默认值 | 详细说明 |
| :--- | :---: | :--- |
| `--source` | `examples/toy_ridge_ood` | 待研究的任务目录路径（含 `model.py`, `eval.py`, `data.py`, `baseline_paper.md`, `task_spec.json`）。 |
| `--prompt` | `None` | 可选的自然语言研究提示词（注入工序 1 局限分析与种子假设生成）。 |
| `--output` | 必填 | 实验输出目录（必须是不存在的新路径，防止覆盖历史产物）。 |
| `--fast-demo` | `False` | 快速冒烟开关：开启后将局限分析与进化轮次均缩减为 `1` 轮（约 6–8 分钟跑通全 6 道工序）。 |
| `--backend` | `codex` | 底层命令行智能体后端，支持 `codex`、`claude` 或 `custom`（配合 `--custom` 传入自定义命令前缀）。 |
| `--model` | `gpt-6.1-sol` | 调用的底层模型名称（如 `gpt-6.1-sol`、`gpt-5.6-sol`）。 |
| `--reasoning-effort` | `low` | 思考档位，可选 `low` / `medium` / `high` / `xhigh`。 |
| `--limitation-rounds` | `16`（fast 为 `1`） | 工序 1 局限提取与核验的最大打回补充轮数。 |
| `--K` / `--S` | `4` / `4` | 工序 3 最大轨迹进化轮数 `K`，以及攒够 `S` 个跑赢全量基线的成功分支即提前进入下一阶段。 |
| `--engineering-budget` | `2` | 工序 2 每个候选分支遇到报错或小幅未达标时，允许工程修补员微调修复的最大次数。 |
| `--ablation-plan-count` | `3`（可设 `3..5`） | 工序 4 每次围绕最优方案规划的单组件减法消融实验组数。 |
| `--ablation-refinement` | `1`（`0` 或 `1`） | 是否开启二阶迭代帕累托减法剪枝（自动剔除无实质增益的冗余模块开关）。 |
| `--max-peer-rounds` | `1`（`0..2`） | 工序 5 场内模拟同行评审与补跑扩展实验轮数（默认 `1` 轮防止审稿器过拟合）。 |
| `--eval-timeout` / `--role-timeout` | `spec` / `240` | 单次运行 `eval.py` 的秒数上限与单次调用 CLI 角色的秒数上限。 |
| `--resume-post-test` | `None` | 从已完成留出测试集评测的快照目录断点续跑工序 6 出厂审计。 |

