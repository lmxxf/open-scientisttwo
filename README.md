# Open-ScientistTwo

**用 `1,605` 行纯 Python 标准库代码，在单核 CPU 上以 `< $2` 成本复刻谷歌 `$3,765` / 题的六阶段自主科研系统。**

本项目参照谷歌云 AI 研究院与滑铁卢大学发表的论文《*ScientistTwo: Pioneering the Human Knowledge Frontier with Autonomous AI*》（[arXiv:2609.19644](https://arxiv.org/abs/2609.19644)），在零第三方 Agent 框架依赖的前提下，完整实现了一套**物理盲隔离闭卷（Clean-Room）六阶段自主科研状态机**：通过无头模式调度命令行 Coding Agent（默认 `Codex CLI`，亦支持 `Claude Code` 或自定义 CLI）自动完成**局限提取与 arXiv 查重 $\rightarrow$ 子集筛查与全量集放大 $\rightarrow$ 轨迹进化 $\rightarrow$ 二阶帕累托减法消融 $\rightarrow$ 六章原生公式 LaTeX/PDF 论文撰写与审稿答辩 $\rightarrow$ `I1–I4` 四道防造假出厂审计**。

- **极致轻量与低成本**：核心包仅 `1,275` 行纯 Python 标准库 + `65` 行中文 [`AGENTS.md`](AGENTS.md) 工作规范；单颗 CPU 核心零 GPU 运行一道顶会基准约 **40 分钟**，折算包月配额成本 **不到 2 美元**（原版论文单题平均运行 2.5 天、耗资 `$3,765` 且未开源）。
- **真闭卷防作弊架构**：评测器 `eval.py` 与数据集 `data.py` 全程驻留父进程内存 `_vault_files`，探索期工作区零竞品指标落盘，内存对象级剥离 `(public_input, private_oracle)` 测试真值，实时拦截越界 Shell 命令与闭包反射。
- **正面同尺子验证**：
  - **谷歌 `ICLR 2026` 全集 5 道题闭卷大满贯**：退回与 `Claude Opus 4.8` 同代的 `GPT-5.6-Sol high` 底座，实现 **`5 / 5 (100%)` 攻破原论文真基线**（含谷歌原版唯一折戟失败题 `TeCh`），`176` 条数值声明 100% 通过 `I1–I4` 审计，在 10 样本零误差校准的斯坦福盲审器下拿下 **均分 `5.48 / 10`（`5/5` 全过 `5.0` 录用线）**；同尺子下谷歌官网公开的 5 篇原版生成论文真身 PDF 因初等数学反例与表格自打脸双吃负分，仅得 **`3.70 / 10`**。
  - **斯坦福官网 [`paperreview.ai`](https://paperreview.ai/) 在线核验**：首批送交斯坦福官方服务器的 5 篇同代 `GPT-5.6-Sol high` 论文斩获 **35 个官方维度 `0` 个 `[-1]`、2 个 `Originality: +1`**，最高 **`6.1 / 10`**（均分 **`5.30 / 10`**，附公开可点击核验 Token）。

> 📚 **延伸文档导航**：
> - **[ORIGINAL_PAPER_ANALYSIS.md](ORIGINAL_PAPER_ANALYSIS.md)**：对谷歌 65 页原论文与四个附录的逆向工程解构（含附录 A.2 角色分工、表 5 审稿器过拟合与表 15/16 减法消融图纸）。
> - **[BENCHMARK_GUIDE.md](BENCHMARK_GUIDE.md)**：基准任务契约说明与如何把你自己的科研代码接入 `open-scientisttwo`。
> - **[DevHistory.md](DevHistory.md)**：从初版实现、三轮独立反作弊审计到 25+ 篇生成论文盲审对决的完整演进档案。

---

## 目录

- [一、环境要求与三步安装](#一环境要求与三步安装)
- [二、如何使用与测试](#二如何使用与测试)
  - [1. 不调大模型：10 秒验证单元测试与 7 道内置真题基线](#1-不调大模型10-秒验证单元测试与-7-道内置真题基线)
  - [2. 8 分钟快速端到端体验（`--fast-demo`）](#2-8-分钟快速端到端体验--fast-demo)
  - [3. 运行完整六阶段闭卷科研演化](#3-运行完整六阶段闭卷科研演化)
  - [4. 论文盲审打分：本地零限流验证器 vs 斯坦福官网在线送审](#4-论文盲审打分本地零限流验证器-vs-斯坦福官网在线送审)
  - [5. 接入你自己的科研课题](#5-接入你自己的科研课题)
- [三、核心架构与防作弊设计](#三核心架构与防作弊设计)
- [四、实测结果与同尺子对决总账](#四实测结果与同尺子对决总账)
  - [1. 谷歌 `ICLR 2026` 全集 5 道考题 Clean-Room 闭卷战绩（`5/5` 全胜，均分 `5.48`）](#1-谷歌-iclr-2026-全集-5-道考题-clean-room-闭卷战绩55-全胜均分-548)
  - [2. 本地斯坦福盲审器四组系统横向对决（含谷歌原版 5 篇真身 PDF 漏洞拆解）](#2-本地斯坦福盲审器四组系统横向对决含谷歌原版-5-篇真身-pdf-漏洞拆解)
  - [3. 斯坦福官网 `paperreview.ai` 在线真分核验成绩单（附公开核验链接）](#3-斯坦福官网-paperreviewai-在线真分核验成绩单附公开核验链接)

---

## 一、环境要求与三步安装

### 1. 系统依赖

- **Python**：`>= 3.10`（唯一第三方 Python 库依赖为运行科学计算基准所需的 `numpy>=1.24`）。
- **LaTeX 与 PDF 工具**：用于将生成的学术手稿编译为双盲顶会排版 `manuscript.pdf`，以及供本地盲审器提取纯文本（`pdftotext`）。Ubuntu / Debian 下可一键安装：
  ```bash
  sudo apt-get update && sudo apt-get install -y \
    texlive-latex-base texlive-latex-extra texlive-fonts-recommended poppler-utils
  ```
- **命令行 Coding Agent**：默认调用已登录的 `codex` CLI（支持通过 `--model` 与 `--reasoning-effort` 切换模型与思考档位）；亦支持 `--backend claude` 调用 `Claude Code`（`claude -p`），或通过 `--backend custom` 接入任意自定义 CLI。

### 2. 三步安装与跑通 41 项单元测试

```bash
git clone https://github.com/lmxxf/open-scientisttwo.git
cd open-scientisttwo

python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[toy]'

# 运行全部 41 项核心状态机、盲隔离防逃逸、I1-I4 审计与基准契约单元测试（约 12 秒）
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest discover -s tests -v
```

安装完成后，既可以直接使用注册好的命令行入口 `open-scientisttwo --help`，也可以使用 `python -m open_scientisttwo.pipeline --help`。

---

## 二、如何使用与测试

仓库内置了 **7 道对标谷歌《ScientistTwo》原论文的顶会真基线闭卷考题**（涵盖 `ICLR 2026` 全集 5 道题 + `ICML 2026 Spotlight` 门面题 + `NeurIPS 2025` 旗舰题，外加 1 道轻量冒烟示例 `examples/toy_ridge_ood`；全部采用确定性随机种子生成评测负载，无需手工下载外部大数据集）：

| 基准目录 | 对标顶会与原论文出处 | 任务内容与闭卷评测真基线 |
| :--- | :--- | :--- |
| `benchmarks/pinet_hcnn` | ICLR 2026 (`arXiv:2508.10480`) | 硬约束神经网络投影层优化（基线：预缓存因子 `Cached Lifted Douglas-Rachford`） |
| `benchmarks/dmsqd_cma` | ICLR 2026 (`arXiv:2601.01082`) | 高维有界质量多样性优化（基线：软阈值退火对角自适应 `sep-CMA-MAE`） |
| `benchmarks/rali_iqa` | ICLR 2026 (`arXiv:2510.11369`) | 纯源域无辅助标签跨域图像质量评估（基线：`Vanilla RALI` 对齐） |
| `benchmarks/tsae_koopman` | ICLR 2026 (`arXiv:2511.05541`) | 时序稀疏自编码器表示学习（基线：字典更新 + 相邻平滑 `Laplacian T-SAE`） |
| `benchmarks/tech_medts` | ICLR 2026 (`arXiv:2602.18473`) | 跨被试多导联医疗脑电/心电时序分类（基线：`CoTAR / TeCh`，**谷歌原版唯一失败题**） |
| `benchmarks/inc_bpe` | ICML 2026 Spotlight (`arXiv:2605.30813`) | 流式逐字节精确增量 BPE 分词加速（谷歌原论文图 2 门面案例，零前缀误差容忍） |
| `benchmarks/ts_rag` | NeurIPS 2025 (`arXiv:2503.07649`) | 检索增强多步非平稳时序预测（谷歌原论文 §4.3 暨附录 D 15 页旗舰案例） |

### 1. 不调大模型：10 秒验证单元测试与 7 道内置真题基线

在不消耗任何大模型 Token 的情况下，可直接单独运行任意基准的 `eval.py` 验证本地环境与基线指标（固定单线程环境变量以保证计时可复现）：

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

# 验证轻量玩具题与代表性顶会真题的子集（subset）/ 全量验证集（full）基线
(cd examples/toy_ridge_ood && python eval.py --mode full --split validation)
(cd benchmarks/pinet_hcnn  && python eval.py --mode full --split validation)
(cd benchmarks/rali_iqa    && python eval.py --mode full --split validation)
(cd benchmarks/tech_medts  && python eval.py --mode full --split validation)
```

### 2. 8 分钟快速端到端体验（`--fast-demo`）

使用 `--fast-demo` 将局限分析与进化轮次压缩为 1 轮，约 6–8 分钟即可完整走通“提假设 $\rightarrow$ 改代码 $\rightarrow$ 跑减法消融 $\rightarrow$ 编译 6 章数学公式 PDF $\rightarrow$ 过 `I1–I4` 四道审计”的全流程：

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

open-scientisttwo \
  --source examples/toy_ridge_ood \
  --fast-demo \
  --output /tmp/ost-toy-demo
```

### 3. 运行完整六阶段闭卷科研演化

正式跑顶会基准时，建议绑定独立物理大核并串行运行（或每个进程绑不同物理核），避免缓存争抢影响延迟类指标测量：

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

# 方案 A：使用默认新代主力底座（gpt-6.1-sol low，速度快、零负分稳定性高）
open-scientisttwo \
  --source benchmarks/pinet_hcnn \
  --model gpt-6.1-sol --reasoning-effort low \
  --K 3 --S 3 --ablation-plan-count 5 \
  --eval-timeout 180 --role-timeout 600 \
  --output /tmp/ost-pinet-61

# 方案 B：复现本仓库同代对标谷歌 Opus 4.8 的 Clean-Room 实验（gpt-5.6-sol high）
open-scientisttwo \
  --source benchmarks/tech_medts \
  --model gpt-5.6-sol --reasoning-effort high \
  --K 3 --S 3 --ablation-plan-count 5 \
  --eval-timeout 180 --role-timeout 900 \
  --output /tmp/ost-tech-56h
```

**常用命令行参数说明**：
- `--source`：待研究的基准目录路径（含 `model.py`、`eval.py`、`data.py`、`baseline_paper.md`、`task_spec.json`）。
- `--output`：实验隔离工作区与最终产物输出目录。
- `--backend`：底层 CLI 后端，可选 `codex`（默认）、`claude` 或 `custom`。
- `--model` / `--reasoning-effort`：指定底层模型名称与推理思考档位（`low` / `medium` / `high` / `xhigh`）。
- `--K` / `--S`：Stage 3 最大轨迹进化轮数（默认 `4`）与保留成功种子数（默认 `4`）。
- `--ablation-plan-count`：Stage 4 规划的单组件减法消融组数（`3..5`，推荐 `5`）。
- `--max-peer-rounds`：Stage 5 场内模拟同行评审与补实验轮数（`0..2`，默认 `1` 防过拟合）。

**运行完成后的核心产物清单（位于 `--output` 目录下）**：
- `manuscript.pdf` / `manuscript.tex` / `manuscript.md`：自动生成的双盲顶会格式英文论文 PDF 与 LaTeX 源码。
- `snapshots/pruned/`（或最优快照目录）：经二阶帕累托减法消融瘦身后的最终 `model.py` 与 `config.json`。
- `audit_report.json`：`I1`（全表数值重跑复核）、`I2`（防篡改与盲隔离锁）、`I3`（arXiv/Crossref 联网真文献核验）、`I4`（正文公式与最终代码逐行对齐）四道审计回执。
- `smoke_receipt.json`：基线验证分、最优验证分、冻结留出测试集（`final_test`）得分及场内审稿汇总单。

### 4. 论文盲审打分：本地零限流验证器 vs 斯坦福官网在线送审

斯坦福官方在线审稿平台 [`https://paperreview.ai/`](https://paperreview.ai/) 对单 IP 限制每 24 小时最多提交 5 篇（超出返回 `HTTP 429`）。为此本仓库同时提供**零限流一比一本地盲审器**与**官网上传客户端**：

```bash
# 方式一：运行自研本地斯坦福盲审验证器（纯 PDF 物理隔离 + 实时 arXiv 查重 + 10 样本零误差回归公式，约 2 分钟出分）
python stanford_local_verifier.py /tmp/ost-tech-56h/manuscript.pdf \
  --output /tmp/local-stanford-review.json

# 方式二：提交至斯坦福官方服务器 paperreview.ai（务必指定 --venue ICLR 以返回 1-10 分制 numerical_score）
python submit_paperreview_ai.py /tmp/ost-tech-56h/manuscript.pdf \
  --venue ICLR --email your_email@example.com \
  --output /tmp/upload-receipt.json

# 凭返回的公开 Token 轮询拉取斯坦福官方审稿全文与正式分数
# （任何人亦可通过浏览器直接访问 https://paperreview.ai/review?token=<YOUR_TOKEN> 在线核验）
python submit_paperreview_ai.py --token <YOUR_TOKEN> \
  --poll 20 --interval 30 \
  --output /tmp/official-stanford-review.json
```

### 5. 接入你自己的科研课题

只需新建一个文件夹并放入以下文件，即可用 `open-scientisttwo --source your_task_dir --output /tmp/run1` 启动自主科研改进（详细规范见 **[BENCHMARK_GUIDE.md](BENCHMARK_GUIDE.md)**）：
1. `model.py`：待改进的基线算法实现（暴露固定入口函数，如 `solve(problem, config=None)`）。
2. `data.py`：构建并返回 `(public_input, private_oracle)`，确保传给 `model.py` 的 `public_input` 不含测试真值。
3. `eval.py`：支持 `--mode {subset,full}` 与 `--split {validation,test}`，在 stdout 打印 JSON 指标（主指标默认键名为 `mse`，或在 `task_spec.json` 中指定 `primary_metric` 与 `higher_is_better`）。
4. `baseline_paper.md` & `task_spec.json`：基线方法原理简述、合法种子文献 DOI 列表与入口函数签名契约。

---

## 三、核心架构与防作弊设计

全仓核心代码共 **`1,605` 行**，零黑盒依赖，结构一目了然：

```text
open-scientisttwo/
├── AGENTS.md                        #  65 行：注入每个隔离工作区的中文通用科研与工程纪律
├── open_scientisttwo/               # 1,275 行：六阶段核心引擎包（纯 Python 标准库）
│   ├── spec.py                      #  27 行：任务契约加载与指标优劣判定
│   ├── runner.py                    # 161 行：无头 CLI 进程组调度、环境变量清洗与越界命令实时熔断
│   ├── pipeline.py                  # 556 行：内存盲隔离保险库 + 六阶段状态机 + 二阶帕累托减法消融
│   ├── audits.py                    # 253 行：I1–I4 四道完整性出厂审计与联网 DOI 核验
│   ├── manuscript.py                # 221 行：原生数学公式、三线表与伪代码 LaTeX/PDF 编译器
│   └── upload.py                    #  57 行：斯坦福 paperreview.ai 三步 S3 预签名上传协议
├── stanford_local_verifier.py       # 221 行：纯 PDF 盲隔离 + 实时 arXiv 查重 + 10 样本零误差校准盲审器
└── submit_paperreview_ai.py         #  44 行：斯坦福官网上传与轮询命令行工具
```

### 三道硬核防作弊与提质设计

1. **内存级物理盲隔离保险库（防开卷抄答案）**：
   - 子代理工作区 `/tmp/ost-ws-*` 内仅放置 `model.py`、`baseline_paper.md`、`task_spec.json`（及可选 `public_api.py`）与 `AGENTS.md`；受保护的 `eval.py` 与 `data.py` 全程以字节流形式保存在父进程内存字典 `_vault_files` 中，仅在 `snapshot()` 评测瞬时写入外部随机目录并在零点几秒后销毁。
   - 前四阶段（探索与消融）只向裁判反馈单一验证集标量分，不落盘含竞品基线名的 `*_metrics.json`（冻结代码进入第 5 阶段写论文时才落盘）；同时静态扫描禁用 `__closure__`、`__globals__`、`inspect` 反射逃逸，并通过 `codex exec --json` 拦截一切越界 Shell 探测。
2. **二阶迭代帕累托减法消融与 `I1–I4` 文码对账（砍花架子、防吹牛）**：
   - Stage 4 围绕最优方案自动跑 5 组单组件减法消融；一旦砍掉冗余开关的 `pruned` 胜出，自动围绕新 `pruned` 再次迭代重测单组件减法，凡退化不足总收益 `1.5%` 的装饰性模块一律剔除。
   - Stage 6 强制重跑复核正文全部数值声明（`I1`）、校验哈希锁（`I2`）、联网核查 `arXiv/Crossref` 真实文献（`I3`），并派独立审计员逐行核对论文公式与最终 `model.py` 生效代码路径（`I4`，不一致则打回重写）。
3. **去八股朴素提示词 + 10 样本零误差校准的本地盲审器**：
   - 对比实验证实：彻底删光迎合审稿器的“高分八股模板”、仅保留 `65` 行 `AGENTS.md` 诚实底线与 4 句朴素 `Writer` 指令后，模型不再拿基础恒等式强凑定理，5 篇 `ICLR 2026` 闭卷论文盲审均分反从 **`5.04` 提升至 `5.48`**。
   - `stanford_local_verifier.py` 基于我们在斯坦福官网实测拿回的 **10 份官方真实审稿 JSON** 最小二乘反解出官方线性回归方程（10 样本一位小数舍入误差 **`0.0`**）：
     $$\text{Score} = 3.950 + 1.275\,S_{\text{Importance}} + 1.000\,S_{\text{PriorWork}} + 0.825\,S_{\text{Soundness}} + 0.725\,S_{\text{Claims}} + 0.550\,S_{\text{Clarity}} + 0.350\,S_{\text{Originality}} + 0.275\,S_{\text{Community}}$$
     其中各维度 $S_i \in \{-1, 0, +1\}$。

---

## 四、实测结果与同尺子对决总账

所有实验生成的完整源码快照、编译好的 `manuscript.pdf`、`I1–I4` 审计报告、本地盲审抓包 JSON 及斯坦福官网原始回执均已归档在 [`benchmarks/results/`](benchmarks/results/) 下，可供逐行复核。

### 1. 谷歌 `ICLR 2026` 全集 5 道考题 Clean-Room 闭卷战绩（`5/5` 全胜，均分 `5.48`）

为了消除“靠新一代模型跨代欺负 `Opus 4.8`”或“挑软柿子捏”的嫌疑，我们退回与 `Opus 4.8` 同代的 **`GPT-5.6-Sol high`**，在 `DGX Spark` 单颗 `3.9 GHz Cortex-X925` CPU 核心上，对谷歌原论文 `ICLR 2026` 赛道的 **全部 5 道考题** 执行了 100% 物理盲隔离闭卷测试（归档于 [`benchmarks/results/iclr2026_cleanroom_gpt56_high/`](benchmarks/results/iclr2026_cleanroom_gpt56_high/)）：

| `ICLR 2026` 全集考题 | `open-scientisttwo` 闭卷自主发现的新算法与生成论文 | 真基线 `val` $\to$ 最优 `val` $\to$ 留出测试集 `final_test` | `I1–I4` 审计 | 本地同尺子盲审分 (`Fine 10-pt`) |
| :--- | :--- | :---: | :---: | :---: |
| **`1. pinet_hcnn`**<br>*(`2508.10480`)* | 谱尺度自适应提升前向—Douglas–Rachford 分裂层<br>([PDF](benchmarks/results/iclr2026_cleanroom_gpt56_high/pinet_hcnn/manuscript.pdf)) | `0.0863` $\to$ `0.0546` $\to$ **`0.0714`** | `37` 条全过 | **`5.8 / 10`**<br>*(细粒度 `5.99`，`0` 个 `-1`)* |
| **`2. dmsqd_cma`**<br>*(`2601.01082`)* | 基于裁剪后实际步长的秩 1 可分离协方差更新<br>([PDF](benchmarks/results/iclr2026_cleanroom_gpt56_high/dmsqd_cma/manuscript.pdf)) | `0.4462` $\to$ `0.4140` $\to$ **`0.4208`** | `36` 条全过 | **`5.8 / 10`**<br>*(细粒度 `6.18`，`0` 个 `-1`)* |
| **`3. rali_iqa`**<br>*(`2510.11369`)* | 标准化 Nyström 核锚点对齐（零辅助标签）<br>([PDF](benchmarks/results/iclr2026_cleanroom_gpt56_high/rali_iqa/manuscript.pdf)) | `0.7483` $\to$ `0.3180` $\to$ **`0.3519`** | `35` 条全过 | **`5.8 / 10`**<br>*(细粒度 `6.13`，`0` 个 `-1`)* |
| **`4. tsae_koopman`**<br>*(`2511.05541`)* | 偏置中心化与容差保护时序稀疏编码<br>([PDF](benchmarks/results/iclr2026_cleanroom_gpt56_high/tsae_koopman/manuscript.pdf)) | `0.5186` $\to$ `0.3314` $\to$ **`0.3383`** | `36` 条全过 | **`5.0 / 10`**<br>*(细粒度 `6.11`)* |
| **`5. tech_medts`**<br>*(`2602.18473`，谷歌折戟题)* | 统一核心相位—协方差多导联生理描述符<br>([PDF](benchmarks/results/iclr2026_cleanroom_gpt56_high/tech_medts/manuscript.pdf)) | `0.2713` $\to$ `0.0423` $\to$ **`0.0451`** | `32` 条全过 | **`5.0 / 10`**<br>*(细粒度 `5.76`)* |
| **全集 5 题总计** | **单核 CPU 零 GPU、单题 `< $2`、约 40 分钟** | **`5 / 5 (100%)` 攻破原论文真基线**<br>*(对比谷歌原版 `4 / 5 = 80%`)* | **共 `176` 条声明 100% 核通** | **均分 `5.48 / 10`**<br>*(细粒度 `6.03`，**`5/5` 全过 `5.0` 录用线**，超谷歌自报 `5.4 ± 0.2`)* |

### 2. 本地斯坦福盲审器四组系统横向对决（含谷歌原版 5 篇真身 PDF 漏洞拆解）

我们从谷歌项目官网（[`scientist-two.github.io`](https://scientist-two.github.io/)）下载了公开的 **5 篇谷歌原版生成论文真身 PDF**（归档于 [`benchmarks/results/google_scientisttwo_originals/`](benchmarks/results/google_scientisttwo_originals/)），与本仓库不同底座/思考档位生成的论文放进同一把 10 样本校准版 `stanford_local_verifier.py` 背靠背盲审：

| 评测系统与底座配置 | 单题算力与成本 | 5 篇本地同尺子校准均分 | 10 分制细粒度均分 | 过 `5.0` 录用线比例 | 35 维负分 (`-1`) 总数 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| ① **谷歌原版 `ScientistTwo` 官网 5 篇真身** (`Opus 4.8`) | 2.5 天 / **`$3,765`** | `3.70 / 10` | `4.85 / 10` | `0 / 5` (`0%`) | `10` 个（每篇双吃 `-1`） |
| ② **`open-scientisttwo`** (`GPT-5.6-Sol low` 同代低思考档) | ~25 分钟 / `< $1` | `4.36 / 10` | `5.00 / 10` | `2 / 5` (`40%`) | `8` 个 |
| ③ **`open-scientisttwo`** (`GPT-5.6-Sol high` **ICLR 全集闭卷**) | ~40 分钟 / **`< $2`** | **`5.48 / 10`** | **`6.03 / 10`** | **`5 / 5` (`100%`)** | `2` 个（`Claims: 0` 负分） |
| ④ **`open-scientisttwo`** (`GPT-6.1-Sol low` 新代主力底座) | ~35 分钟 / **`< $2`** | **`5.68 / 10`** | **`6.21 / 10`** | **`5 / 5` (`100%`)** | **`0` 个（零负分）** |

**附：本地盲审器从谷歌官网 5 篇原版真身 PDF 中当场抓出的初等数学反例与数据穿帮**（完整报告见 [`google_scientisttwo_originals/*.json`](benchmarks/results/google_scientisttwo_originals/)）：
- **`LLMs_VD-STrans.pdf`（流式分词门面题）**：正文宣称在 `2.80 GHz` 下耗时 `2.41 ns` 等于 `5.31` 个时钟周期（实为 $2.80 \times 2.41 = 6.75$ 周期）；表 2 回退率达 `1.33%`，直接打脸摘要与正文声称的 `< 0.8%`。
- **`Others_ANSE.pdf`（硬约束投影）**：Theorem 3 声称步长受 $1/\eta$ 限制可“无条件保证严格留在可行域内”；盲审器构造一维区间 $0 < w < 0.001$、在 $w=0.00025$ 处代入论文参数 $\eta=150$，一步更新后 $w \approx 0.00692 > 0.001$ 直接飞出可行域，且首页未删模板假署名 `Ambitious AI Researcher, 123 AI Avenue, ML City`。
- **`Others_DynaSpec-RAG.pdf`（15 页时序旗舰案例）**：公式 2 声称精确 $C^0$ 边界连续但尺度比不为 1 时恒不成立；正文声称严格防止负迁移，表 1/7 却在多个数据集恶化，且表 9 消融显示主打注意力机制不如简单均匀平均。
- **`Interpretability_SHEAF-SAE.pdf`（时序稀疏自编码器）**：公式 9 层上同调定义域维数写成 $dW$（与自家附录 A.2 的 $(W+1)h$ 自相矛盾）；表 4 拿掉主打 `Sheaf` 与 `Koopman` 模块后语义分与 MMLU 反而更高。
- **`Others_LC-FTT.pdf`（高维质量多样性优化）**：球面随机方向期望漏乘维度因子 $1/k$，导致声称随维度饱和的自适应系数在 $k>4$ 时反而单调衰减；且两组 $n_1=n_2=5$ 样本的双侧精确 Mann-Whitney $U$ 检验最小可能非零 $p$ 值为 $2/\binom{10}{5} = 0.00794$，表内却印出突破组合数学下限的 $p = 0.004$。

### 3. 斯坦福官网 `paperreview.ai` 在线真分核验成绩单（附公开核验链接）

除本地同尺子盲审外，我们将前一批跑出的 5 篇同代 `GPT-5.6-Sol high` 生成论文提交至斯坦福官方服务器 [`https://paperreview.ai/`](https://paperreview.ai/)（ICLR 通道），拿回了带公开核验 Token 的第三方在线成绩单（原始 JSON 存档于 [`benchmarks/results/stanford_official_reviews/gpt56_high/`](benchmarks/results/stanford_official_reviews/gpt56_high/)）：

| 提交基准（对标赛道） | 斯坦福官网 `TRIPLE_SCORES` 七维官方打分 | 斯坦福官网在线真分 | 官方公开可点击核验链接 |
| :--- | :--- | :---: | :--- |
| **`1. dmsqd_cma`** *(ICLR 2026)* | **`Originality: +1`**, **`Importance: +1`**, **`Clarity: +1`**，其余 4 维 `0`（`0` 个 `-1`） | **`6.1 / 10`** | [paperreview.ai/review?token=Y3Zf8HWq...](https://paperreview.ai/review?token=Y3Zf8HWqM5HLwXolZFsjbKTO3aafRouD181SXr0-s0I) |
| **`2. ts_rag`** *(NeurIPS 2025)* | **`Importance: +1`**, **`Clarity: +1`**，其余 5 维 `0`（`0` 个 `-1`） | **`5.8 / 10`** | [paperreview.ai/review?token=fW5DAA5r...](https://paperreview.ai/review?token=fW5DAA5rZf-2Lvf6iqZmRyW61iRX97SbXLv5C4BhSE4) |
| **`3. inc_bpe`** *(ICML 2026)* | **`Originality: +1`**, **`Importance: +1`**，其余 5 维 `0`（`0` 个 `-1`） | **`5.6 / 10`** | [paperreview.ai/review?token=995k6nnL...](https://paperreview.ai/review?token=995k6nnLO1MYBHH0fwTvApvyXT4SgaSGpolm5ITPoUI) |
| **`4. pinet_hcnn`** *(ICLR 2026)* | **`Clarity: +1`**，其余 6 维 `0`（`0` 个 `-1`） | **`4.5 / 10`** | [paperreview.ai/review?token=iNsxCky4...](https://paperreview.ai/review?token=iNsxCky4XJdLuLJnrdRpbfiOF8VSz9wJCzB9hMp8ZZU) |
| **`5. tsae_koopman`** *(ICLR 2026)* | **`Clarity: +1`**，其余 6 维 `0`（`0` 个 `-1`） | **`4.5 / 10`** | [paperreview.ai/review?token=vmB0cJOL...](https://paperreview.ai/review?token=vmB0cJOLiSf4J9ghFzBe5iLnoXTbp9Lec7DGGGS9bbo) |
| **首批 5 篇官网总计** | **35 个官方维度 `0` 个 `[-1]`（100% 零负分），连摘 2 个 `Originality: +1`** | **均分 `5.30 / 10`** | 最高 **`6.1`** 追平人类 ICML Spotlight 原论文均分 |

---

## License

MIT License
