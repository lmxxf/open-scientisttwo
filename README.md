# Open-ScientistTwo

**用 `1,540` 行纯 Python 标准库代码（配 `65` 行 `AGENTS.md`），在日常包月配额内复刻谷歌六阶段自主科研系统。**

本项目参照谷歌云 AI 研究院与滑铁卢大学发表的论文《*ScientistTwo: Pioneering the Human Knowledge Frontier with Autonomous AI*》（[arXiv:2609.19644](https://arxiv.org/abs/2609.19644)），在零第三方 Agent 框架依赖的前提下，完整实现了一套**防偷看闭卷六阶段自主科研状态机**：通过无头模式调度命令行 Coding Agent（默认 `Codex CLI`，亦支持 `Claude Code`）自动完成 **读题与 arXiv 查重 $\rightarrow$ 切分支改代码与大小集验证 $\rightarrow$ 成败轨迹进化 $\rightarrow$ 二阶帕累托减法消融 $\rightarrow$ 六章原生公式 LaTeX/PDF 论文编译 $\rightarrow$ `I1–I4` 四道出厂审计**。

- **轻量省钱**：核心包仅 `1,275` 行纯 Python 标准库 + `65` 行中文 [`AGENTS.md`](AGENTS.md)；单核 CPU 零 GPU 跑通一道顶会题约 **35–80 分钟**，折算包月额度 **不到 2 美元**（谷歌原版单题跑 2.5 天、烧 `$3,765` 且未开源）。
- **真闭卷防作弊**：评测脚本 `eval.py` 与数据 `data.py` 存在父进程内存中不放进 Agent 工作目录，传参剥离标准答案，代码冻结前不落盘竞品对比表，实时拦截越界 Shell 命令。
- **同尺子实测对决**：
  - **谷歌 `ICLR 2026` 全集 5 道题闭卷大满贯**：退回与 `Claude Opus 4.8` 同代同档的 `GPT-5.6-Sol high`，实现 **`5 / 5 (100%)` 攻破原论文真基线**（含谷歌唯一失败题 `TeCh`），在 10 样本零误差校准的斯坦福盲审器下拿下 **均分 `5.48 / 10`（`5/5` 全过 `5.0` 录用线）**；同尺子下谷歌官网公开的 5 篇原版生成论文真身 PDF 因初等算术反例与表格自打脸双吃负分，仅得 **`3.70 / 10`**。
  - **斯坦福官网 [`paperreview.ai`](https://paperreview.ai/) 在线真分**：首批送审 5 篇斩获 **35 个官方维度 `0` 个 `[-1]`、2 个 `Originality: +1`**，最高 **`6.1 / 10`**（均分 **`5.30 / 10`**，附公开可点击核验链接）。

> 📚 **进阶文档导航**（外层 README 保持极简，参数细节与原理拆解请看里层文档）：
> - **[BENCHMARK_GUIDE.md](BENCHMARK_GUIDE.md)**：全部 CLI 进阶调参表、7 道内置顶会基准指标说明与自定义课题接入细则。
> - **[ORIGINAL_PAPER_ANALYSIS.md](ORIGINAL_PAPER_ANALYSIS.md)**：对谷歌 65 页原论文与四个附录的逆向解构图纸。
> - **[DevHistory.md](DevHistory.md)**：从初版实现、三轮反作弊审计到 25+ 篇论文盲审对决的完整实验记录。

---

## 一、三步安装

1. **系统环境**：`Python >= 3.10`，已安装并登录 `codex` CLI（或 `claude` CLI），以及用于编译论文 PDF 的 `pdflatex` 与 `pdftotext`（Ubuntu / Debian 一键安装）：
   ```bash
   sudo apt-get update && sudo apt-get install -y \
     texlive-latex-base texlive-latex-extra texlive-fonts-recommended poppler-utils
   ```

2. **克隆安装并运行单元测试（42 项测试约 12 秒）**：
   ```bash
   git clone https://github.com/lmxxf/open-scientisttwo.git
   cd open-scientisttwo

   python3 -m venv .venv && source .venv/bin/activate
   pip install -e '.[toy]'

   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest discover -s tests -v
   ```

---

## 二、快速上手：两个直接可跑的 Demo

### 1. 单行快速体验 Demo（8 分钟，带一句提示词跑通全流程出 PDF）

仓库自带了一道入门玩具题 `examples/toy_ridge_ood`（**脏数据污染下的线性回归**）：训练数据里混入了 `12%` 的强噪声离群点，而初始 `model.py` 只写了最脆弱的普通最小二乘法（OLS，验证集误差 MSE 高达 `1.99`）。

直接敲下面这一行带 `--prompt` 提示词的命令：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 open-scientisttwo \
  --source examples/toy_ridge_ood \
  --prompt "针对训练集存在 12% 离群脏点污染的问题，改进 model.py 中的回归算法以降低验证集 MSE，并给出理论分析与消融实验" \
  --fast-demo \
  --output /tmp/ost-toy-demo
```

等约 6–8 分钟跑完，直接打开 `/tmp/ost-toy-demo/manuscript.pdf`：你会看到 AI 自动检索鲁棒回归文献，把 `model.py` 改写为自适应残差尺度的 Huber 迭代重加权最小二乘（将误差从 `1.99` 压到 `0.04`），自动跑完减法消融、通过 `I1–I4` 四道核查，并编译出了一篇排版完整的 6 章英文数学论文。

---

### 2. 完整科研流程 Demo（从准备课题到跑出顶会论文与斯坦福盲审分，共 4 步）

下面展示一个真实的科研改进项目是怎么从头到尾跑通的（你可以直接拿仓库内置的 7 道顶会真题跑，也可以照着 Step 1 放自己的代码跑）：

#### Step 1：准备一个包含 4 个文件的课题文件夹（例如 `my_task/`，或直接使用内置的 `benchmarks/pinet_hcnn`）

```text
my_task/
├── model.py            # 你的初始基线算法代码（AI 只被允许修改这个文件）
├── baseline_paper.md   # 几段话写清原算法原理与你想解决的痛点
├── task_spec.json      # 10 行 JSON：写明主指标名字（如 mse）、越小越好还是越大越好
├── data.py             # 数据加载函数（返回公开输入与私有标准答案，AI 看不到此文件）
└── eval.py             # 评测脚本，跑完打印一行 {"mse": ...}（AI 看不到此文件）
```

> 先在本地花 3 秒验证一下初始基线能跑通（以内置的 ICLR 2026 硬约束优化真题 `benchmarks/pinet_hcnn` 为例）：
> ```bash
> (cd benchmarks/pinet_hcnn && OPENBLAS_NUM_THREADS=1 python eval.py --mode full --split validation)
> # 输出初始基线综合损失：{"mse": 0.0863...}
> ```
>
> **🔌 可选独立前置外挂（`论文 + GitHub 仓库 -> 标准考题文件夹`）**：如果你手里只有一篇论文和一个外部 GitHub 仓库，不想手写上面这几个文件，可以直接运行核心引擎之外的独立外挂脚本 `repo_to_benchmark.py`——它会先做可行性预检（若原仓强依赖私有受限数据或本机缺失的底层硬件算子，会直接说明原因拒绝开启项目；若可转化，则自动提取 `model.py / data.py / eval.py` 并跑通五道基线与盲隔离验收）：
> ```bash
> python repo_to_benchmark.py \
>   --repo https://github.com/Liuhong99/Sophia.git \
>   --paper 2305.14342 \
>   --output /tmp/my_sophia_bench
> ```

#### Step 2：启动完整的 6 道工序自主科研演化（约 35–60 分钟）

去掉 `--fast-demo` 后，系统会完整执行多轮候选生成、Git 多分支子集快筛与全量验证、基于历史成败记录的杂交进化、二阶减法消融瘦身、模拟审稿人挑刺补实验、留出测试集终考以及 `I1–I4` 文码逐行对账：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 open-scientisttwo \
  --source benchmarks/pinet_hcnn \
  --prompt "在不牺牲线性等式与盒式不等式可行性的前提下，改进算子分裂投影层的病态尺度收敛速度" \
  --ablation-plan-count 5 \
  --output /tmp/ost-pinet-full
```

跑完后在 `/tmp/ost-pinet-full/` 下即可拿到：
- `manuscript.pdf`：双盲顶会排版的完整英文论文；
- `snapshots/pruned/model.py`：砍掉一切冗余花架子后的最终算法源码；
- `audit_report.json` & `smoke_receipt.json`：`I1–I4` 四道防造假审计回执与测试集终考成绩单。

#### Step 3：用本地斯坦福盲审验证器给论文打分（零限流，约 2 分钟）

斯坦福官网每天每 IP 限审 5 篇。本地开发迭代时，直接运行自研的同机制盲审器（只读提取出的 PDF 文本 ＋ 实时联网查 `arXiv` 近邻文献 ＋ 代入 10 份官网真值反解出的精确回归权重）：

```bash
python stanford_local_verifier.py /tmp/ost-pinet-full/manuscript.pdf \
  --output /tmp/local-stanford-review.json
```

#### Step 4（可选）：一键上传至斯坦福官方审稿平台 `paperreview.ai` 拿公开核验链接

```bash
# 1) 提交 PDF 至斯坦福官方服务器（必须传 --venue ICLR 才会返回 1-10 分制分数）
python submit_paperreview_ai.py /tmp/ost-pinet-full/manuscript.pdf \
  --venue ICLR --email your_email@example.com \
  --output /tmp/upload-receipt.json

# 2) 用 upload-receipt.json 里返回的 token 轮询拉取官方审稿报告
# （任何人浏览器打开 https://paperreview.ai/review?token=<YOUR_TOKEN> 均可在线查看）
python submit_paperreview_ai.py --token <YOUR_TOKEN> \
  --poll 20 --interval 30 \
  --output /tmp/official-stanford-review.json
```

> 💡 **内置的 7 道谷歌同款顶会闭卷真题**（可直接传给 `--source` 运行，全部参数细节见 **[BENCHMARK_GUIDE.md](BENCHMARK_GUIDE.md)**）：
> - **`ICLR 2026` 全集 5 题**：`benchmarks/pinet_hcnn`（硬约束投影层）、`benchmarks/dmsqd_cma`（高维质量多样性优化）、`benchmarks/rali_iqa`（跨域无监督图像质量评估）、`benchmarks/tsae_koopman`（时序稀疏自编码器）、`benchmarks/tech_medts`（跨被试多导联脑电/心电分类，谷歌原版折戟题）；
> - **门面与旗舰 2 题**：`benchmarks/inc_bpe`（ICML 2026 流式增量分词加速）、`benchmarks/ts_rag`（NeurIPS 2025 检索增强时序预测）。

---

## 三、核心架构（v0.1 核心与判分上传工具 1,540 行纯标准库，外加独立前置转换外挂）

```text
open-scientisttwo/
├── AGENTS.md                        #  65 行：注入每个临时工作区的中文通用科研与工程纪律
├── open_scientisttwo/               # 六阶段核心引擎包（1,275 行纯 Python 标准库）
│   ├── pipeline.py                  # 主控状态机：串联 6 道工序、父进程内存藏考卷、二阶减法消融
│   ├── runner.py                    # 每次拉起用完即销毁的临时 CLI 上下文，事后审计越界命令
│   ├── audits.py                    # I1 清单重算、I2 哈希锁、I3 联网核 DOI、I4 文码对齐检查
│   ├── manuscript.py                # 原生数学公式、三线表与伪代码 LaTeX/PDF 编译器
│   ├── spec.py                      # 任务契约加载与指标方向判定
│   └── upload.py                    # 斯坦福 paperreview.ai 三步 S3 预签名上传客户端
├── repo_to_benchmark.py             # [独立前置外挂] 论文 + GitHub 仓库 -> 标准考场目录（不可行则拒绝退出）
├── stanford_local_verifier.py       # [独立盲审外挂] 纯 PDF 文本隔离 + 实时 arXiv 查重 + 10 样本拟合盲审器
└── submit_paperreview_ai.py         # [独立上传外挂] 斯坦福官网上传与轮询命令行工具
```

---

## 四、我们的测试结果与同尺子对决总账

所有实验生成的完整源码快照、编译好的 `manuscript.pdf`、`I1–I4` 审计报告、本地盲审抓包 JSON 及斯坦福官网原始回执均已归档在 [`benchmarks/results/`](benchmarks/results/) 下。

### 1. 谷歌 `ICLR 2026` 全集 5 道考题闭卷战绩（`5/5` 全胜，均分 `5.48`）

为了避免靠新模型跨代占便宜，除了测试低思考档的新模型 `GPT-6.1-Sol low`（5 篇均分 **`5.68 / 10`**、`0` 个 `-1`）外，我们专门退回与谷歌原版 `Claude Code (Opus 4.8)` 同代、同样开 `high` 档的 **`GPT-5.6-Sol high`**，在单颗 CPU 核心上跑穿了谷歌原论文 `ICLR 2026` 赛道的 **全部 5 道考题**（归档于 [`benchmarks/results/iclr2026_cleanroom_gpt56_high/`](benchmarks/results/iclr2026_cleanroom_gpt56_high/)）：

| `ICLR 2026` 全集考题 | `open-scientisttwo` 自主发现的新算法与生成论文 | 真基线 `val` $\to$ 最优 `val` $\to$ 留出测试集 `final_test` | `I1–I4` 审计 | 本地同尺子盲审分 (`Fine 10-pt`) |
| :--- | :--- | :---: | :---: | :---: |
| **`1. pinet_hcnn`**<br>*(`2508.10480`)* | 谱尺度自适应提升前向—Douglas–Rachford 分裂层 ([PDF](benchmarks/results/iclr2026_cleanroom_gpt56_high/pinet_hcnn/manuscript.pdf)) | `0.0863` $\to$ `0.0546` $\to$ **`0.0714`** | `37` 条全过 | **`5.8 / 10`** *(细粒度 `5.99`)* |
| **`2. dmsqd_cma`**<br>*(`2601.01082`)* | 基于裁剪后实际步长的秩 1 可分离协方差更新 ([PDF](benchmarks/results/iclr2026_cleanroom_gpt56_high/dmsqd_cma/manuscript.pdf)) | `0.4462` $\to$ `0.4140` $\to$ **`0.4208`** | `36` 条全过 | **`5.8 / 10`** *(细粒度 `6.18`)* |
| **`3. rali_iqa`**<br>*(`2510.11369`)* | 标准化 Nyström 核锚点对齐（零辅助标签） ([PDF](benchmarks/results/iclr2026_cleanroom_gpt56_high/rali_iqa/manuscript.pdf)) | `0.7483` $\to$ `0.3180` $\to$ **`0.3519`** | `35` 条全过 | **`5.8 / 10`** *(细粒度 `6.13`)* |
| **`4. tsae_koopman`**<br>*(`2511.05541`)* | 偏置中心化与容差保护时序稀疏编码 ([PDF](benchmarks/results/iclr2026_cleanroom_gpt56_high/tsae_koopman/manuscript.pdf)) | `0.5186` $\to$ `0.3314` $\to$ **`0.3383`** | `36` 条全过 | **`5.0 / 10`** *(细粒度 `6.11`)* |
| **`5. tech_medts`**<br>*(`2602.18473`，谷歌折戟题)* | 统一核心相位—协方差多导联生理描述符 ([PDF](benchmarks/results/iclr2026_cleanroom_gpt56_high/tech_medts/manuscript.pdf)) | `0.2713` $\to$ `0.0423` $\to$ **`0.0451`** | `32` 条全过 | **`5.0 / 10`** *(细粒度 `5.76`)* |
| **全集 5 题总计** | **单核 CPU 零 GPU、单题 `< $2`** | **`5 / 5 (100%)` 攻破原论文真基线** *(vs 谷歌原版 `4/5`)* | **`176` 条全过** | **均分 `5.48 / 10`（`5/5` 全过 `5.0` 线）** |

### 2. 本地斯坦福盲审器三组系统横向对决（对比谷歌官网 5 篇原版真身 PDF）

我们将谷歌项目官网（[`scientist-two.github.io`](https://scientist-two.github.io/)）公开的 **5 篇谷歌原版生成论文真身 PDF**（归档于 [`benchmarks/results/google_scientisttwo_originals/`](benchmarks/results/google_scientisttwo_originals/)）送入同一把 10 样本零误差校准版 `stanford_local_verifier.py` 背靠背盲审：

| 评测系统与底座配置 | 单题算力与成本 | 5 篇本地同尺子校准均分 | 10 分制细粒度均分 | 过 `5.0` 录用线比例 | 35 维负分 (`-1`) 总数 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| ① **谷歌原版 `ScientistTwo` 官网 5 篇真身** (`Opus 4.8 high`) | 2.5 天 / **`$3,765`** | `3.70 / 10` | `4.85 / 10` | `0 / 5` (`0%`) | `10` 个（每篇均被抓出算术/数学反例或消融打脸） |
| ② **`open-scientisttwo` 同代对标** (`GPT-5.6-Sol high` ICLR 全集) | ~70 分钟 / **`< $2`** | **`5.48 / 10`** | **`6.03 / 10`** | **`5 / 5` (`100%`)** | `2` 个（`Claims: 0` 负分） |
| ③ **`open-scientisttwo` 跨代低思考** (`GPT-6.1-Sol low`) | ~35 分钟 / **`< $2`** | **`5.68 / 10`** | **`6.21 / 10`** | **`5 / 5` (`100%`)** | **`0` 个（零负分）** |

### 3. 斯坦福官网 `paperreview.ai` 在线真分核验成绩单（两批共 10 篇公开核验链接）

- **第二批（`ICLR 2026` 主题 5 道新版闭卷合成基准，`GPT-5.6-Sol high`，存档于 [`stanford_official_reviews/iclr2026_cleanroom_5papers/`](benchmarks/results/stanford_official_reviews/iclr2026_cleanroom_5papers/)）**：`Claims_Support` 全员零负分；与谷歌成功同款 4 题官网均分 **`4.88 / 10`**（含折戟题 `tech_medts` 的 5 题全集均分 **`4.60 / 10`**，主要受限于单核 CPU 小规模合成沙盘未跑真实大型数据集）：
  1. **`rali_iqa`**：**`5.8 / 10`**（`Clarity: +1, Importance: +1`，`0` 个 `-1`）—— [paperreview.ai/review?token=rDIsjSb-...](https://paperreview.ai/review?token=rDIsjSb-tSTI3BxCcnGFUWWcFMstc8Xg4VyyE-wJi_c)
  2. **`tsae_koopman`**：**`4.8 / 10`**（`Clarity: +1, Importance: +1, Soundness: -1, Originality: -1`）—— [paperreview.ai/review?token=5WGh1lRq...](https://paperreview.ai/review?token=5WGh1lRqOqH6Vrt1S95TnfXXXMXdWEKnTnyytxhB5IM)
  3. **`dmsqd_cma`**：**`4.5 / 10`**（`Clarity: +1`，`0` 个 `-1`）—— [paperreview.ai/review?token=BEVYLjqG...](https://paperreview.ai/review?token=BEVYLjqGb7ERKfDSJBtKeWANsxwbtW2GH_eL_kJcPTY)
  4. **`pinet_hcnn`**：**`4.4 / 10`**（`Clarity: +1, Originality: -1`）—— [paperreview.ai/review?token=btHvmxwZ...](https://paperreview.ai/review?token=btHvmxwZz70d4GJ9Td8JeRnI80GPDBXX9UAmZXFuCw4)
  5. **`tech_medts`** *(谷歌折戟题)*：**`3.5 / 10`**（`Importance: +1, Soundness: -1, Prior_Work: -1`）—— [paperreview.ai/review?token=jTGw5pI7...](https://paperreview.ai/review?token=jTGw5pI7S-PZWr61PR_o2FSLIqxVkuvOzFEFl8Rd72A)

- **第一批（早期跨赛道 5 篇 `GPT-5.6-Sol high` 生成论文，存档于 [`stanford_official_reviews/gpt56_high/`](benchmarks/results/stanford_official_reviews/gpt56_high/)）**：

| 提交基准（对标赛道） | 斯坦福官网 `TRIPLE_SCORES` 七维官方打分 | 斯坦福官网在线真分 | 官方公开可点击核验链接 |
| :--- | :--- | :---: | :--- |
| **`1. dmsqd_cma`** *(ICLR 2026)* | **`Originality: +1`**, **`Importance: +1`**, **`Clarity: +1`**，其余 4 维 `0` | **`6.1 / 10`** | [paperreview.ai/review?token=Y3Zf8HWq...](https://paperreview.ai/review?token=Y3Zf8HWqM5HLwXolZFsjbKTO3aafRouD181SXr0-s0I) |
| **`2. ts_rag`** *(NeurIPS 2025)* | **`Importance: +1`**, **`Clarity: +1`**，其余 5 维 `0` | **`5.8 / 10`** | [paperreview.ai/review?token=fW5DAA5r...](https://paperreview.ai/review?token=fW5DAA5rZf-2Lvf6iqZmRyW61iRX97SbXLv5C4BhSE4) |
| **`3. inc_bpe`** *(ICML 2026)* | **`Originality: +1`**, **`Importance: +1`**，其余 5 维 `0` | **`5.6 / 10`** | [paperreview.ai/review?token=995k6nnL...](https://paperreview.ai/review?token=995k6nnLO1MYBHH0fwTvApvyXT4SgaSGpolm5ITPoUI) |
| **`4. pinet_hcnn`** *(ICLR 2026)* | **`Clarity: +1`**，其余 6 维 `0` | **`4.5 / 10`** | [paperreview.ai/review?token=iNsxCky4...](https://paperreview.ai/review?token=iNsxCky4XJdLuLJnrdRpbfiOF8VSz9wJCzB9hMp8ZZU) |
| **`5. tsae_koopman`** *(ICLR 2026)* | **`Clarity: +1`**，其余 6 维 `0` | **`4.5 / 10`** | [paperreview.ai/review?token=vmB0cJOL...](https://paperreview.ai/review?token=vmB0cJOLiSf4J9ghFzBe5iLnoXTbp9Lec7DGGGS9bbo) |
| **首批 5 篇官网总计** | **35 个官方维度 `0` 个 `[-1]`，连摘 2 个 `Originality: +1`** | **均分 `5.30 / 10`** | 均可直接在斯坦福官网点开查验 |

---

## License

MIT License
