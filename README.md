# CoT：思维链的理论地图

**基于任务—理论匹配评估 Chain-of-Thought 的解释力**

本仓库包含论文 **《Theoretical Map of Thought Chains: Evaluating Explanatory Power Based on Task-Theory Matching》** 的配套分析与可视化脚本。作者为 Youtian Zhang（北京科技大学数理学院）。

本项目使用统一的效应量指标，在十个推理任务上比较六种理论，以解释思维链（Chain-of-Thought，CoT）提示为何能帮助大语言模型（LLM）。核心观点是：一种 CoT 理论解释力的强弱，取决于它与任务的匹配程度。

> **范围说明。** 这些脚本分析的是论文及其引用文献已经报告的汇总准确率。数值输入直接写在 Python 文件中。本仓库不训练或调用大语言模型，也不包含提示词、模型生成结果或原始基准数据集。

## 核心发现

论文报告了四项主要结论：

- **CoT 并非由单一机制解释。** 其解释模式具有任务依赖性。
- **表达力/复杂度理论（A1）** 对高并行难度任务（如 `CircuitValue` 和 `LastLetter`）上的提升解释得最好，这些任务的相对提升尤为显著。
- **统计学习理论（A2）** 对真实世界数学推理任务（如 `GSM8K` 和 `AQuA`）的解释最为一致，支持了“中间步骤可作为额外监督信号”的观点。
- **认知启发理论（A5）** 在没有示例的零样本（zero-shot）设置下仍然具有解释力：论文报告的提升约为 `w ≈ 0.90`。

论文按平均相对提升率给出的综合排名如下。它只是对已填入的理论—任务数值的描述性汇总，并非对“哪种理论普遍最优”的受控估计。

| 排名 | 理论 | 论文报告的平均 `w` |
| --- | --- | ---: |
| 1 | A5 — 认知启发理论（Cognitive Heuristic） | 4.20 |
| 2 | A1 — 表达力/复杂度理论（Expressiveness / Complexity） | 4.18 |
| 3 | A3 — 优化动力学理论（Optimization Dynamics） | 3.00 |
| 4 | A6 — 信息论（Information Theory） | 0.88 |
| 5 | A2 — 统计学习理论（Statistical Learning） | 0.66 |
| 6 | A4 — 隐式纵向推理（Implicit Vertical Reasoning） | 0.29 |

论文将 A4 单独处理，因为其在 `5×5 Multiplication` 上的数值 `49.7` 远高于其他所有条目。该排名应结合任务—理论地图一起理解，而不应视为普遍适用的理论排序。

在任务层面，论文表 2 报告了八个任务的 `p < 0.0001`：`LastLetter`、`CircuitValue`、`Llama-3-8B Arithmetic`、`MultiArith`、`CoinFlip`、`GSM8K`、`5×5 Multiplication` 和 `Parity`；`AQuA` 的 `p = 0.0117`，`GSM8K-Aug` 的 `p = 0.02`。仓库中的检验脚本是根据四舍五入后的准确率进行的简化重构，其结果见下文[统计显著性检验](#2-统计显著性检验)小节，在 `GSM8K-Aug` 上与论文不同。

## 仓库内容

| 文件 | 作用 |
| --- | --- |
| [`Heatmap.py`](Heatmap.py) | 构建并显示带数值标注的理论 × 任务热图，涵盖 13 个已填入的 `w` 值。 |
| [`Precision test and randomization test.py`](Precision%20test%20and%20randomization%20test.py) | 对十个任务的准确率进行单侧 Fisher 精确检验和 10,000 次随机化置换检验。尽管文件名中有 “Precision”，脚本实际实现的是显著性检验。 |
| [`LICENSE`](LICENSE) | 代码的 MIT 许可证。 |
| [`.gitignore`](.gitignore) | 标准 Python 忽略规则。 |

## 研究框架

### 六种 CoT 理论

以下编号与 `Heatmap.py` 及论文保持一致。

| 编号 | 理论视角 | 核心观点 |
| --- | --- | --- |
| A1 | 表达力/复杂度（Expressiveness / Complexity） | CoT 增加串行计算步骤，使 Transformer 能够突破并行计算能力的限制（例如 `TC⁰`/`AC⁰`）。 |
| A2 | 统计学习（Statistical Learning） | 中间步骤提供额外的监督信号，并提高样本效率。 |
| A3 | 优化动力学（Optimization Dynamics） | CoT 稳定梯度路径，使优化过程更加平滑。 |
| A4 | 隐式纵向推理（Implicit Vertical Reasoning） | CoT 通过模型隐状态中的隐式纵向推理发挥作用。 |
| A5 | 认知启发 / 灵感（Cognitive Heuristic / Inspiration） | CoT 激发更慢的、“系统 2”式的推理过程，提高推理可靠性。`Heatmap.py` 将这一行标为 “Cognitive Inspiration”。 |
| A6 | 信息论（Information Theory） | 每一步 CoT 都应为最终答案提供信息增益。 |

### 任务与证据

分析涵盖十个任务：其中六个被标记为合成（synthetic）任务，四个被标记为真实（authentic）任务，包括 `GSM8K`、`AQuA`、`GSM8K-Aug` 和 `Llama-3-8B Arithmetic` 等数学推理任务。输入准确率来自论文引用的报告，并以四舍五入后的小数形式硬编码在两个脚本中。

### 相对提升率

核心指标是**相对提升率**：

$$
w = \frac{\mathrm{Acc}_{\mathrm{CoT}} - \mathrm{Acc}_{\mathrm{no}}}{\mathrm{Acc}_{\mathrm{no}}}
$$

其中 `Acc_no` 是无 CoT 时的准确率，`Acc_CoT` 是使用 CoT 时的准确率。例如，准确率从 10% 提升到 85%，则 `w = (0.85 − 0.10) / 0.10 = 7.5`。该指标无量纲，因此可以跨不同基线难度的任务进行比较。`w = 7.5` 表示相对基线提高 750%，而不是准确率提高 7.5 个百分点。

论文使用该指标来横向比较不同理论的解释力，而不是用它替代绝对准确率。

## 方法

### 1. 任务—理论热图

`Heatmap.py` 将已报告的 `w` 值排成一个稀疏的 6 × 10 矩阵，并用 Seaborn 渲染。

- 行对应六种理论 `A1`–`A6`。
- 列对应十个任务：`Circuit`、`GSM8K`、`5×5 Multiplication`、`CoinFlip`、`MultiArith`、`AQuA`、`GSM8K-Aug`、`LastLetter`、`Parity` 和 `Llama-3-8B Arithmetic`。
- 60 个单元格中只有 **13 个**有报告值：

| 理论 | `Heatmap.py` 中填入的条目：任务 = `w` |
| --- | --- |
| A1 — 表达力（Expressiveness） | `Circuit` = 5.3；`MultiArith` = 3.0；`LastLetter` = 7.5；`Parity` = 0.90 |
| A2 — 统计学习（Statistical Learning） | `GSM8K` = 0.86；`AQuA` = 0.45 |
| A3 — 优化动力学（Optimization Dynamics） | `MultiArith` = 3.0 |
| A4 — 隐式纵向推理（Implicit Vertical Reasoning） | `5×5 Multiplication` = 49.7；`GSM8K-Aug` = 0.29 |
| A5 — 认知启发（Cognitive Inspiration） | `CoinFlip` = 0.90；`LastLetter` = 7.5 |
| A6 — 信息论（Information Theory） | `GSM8K` = 0.86；`Llama-3-8B Arithmetic` = 0.90 |

缺失组合会被**掩码并以灰色显示**，不会被当作 0。脚本内部先把 `NaN` 临时替换为 `-999` 以便 Seaborn 绘制矩阵，再用布尔掩码隐藏这些单元格。颜色范围采用原始数据的最小值与最大值，调色板为 `YlGnBu`，并为缺失单元加入灰色。每个单元格都标注保留两位小数的 `w` 值。

图形通过 `plt.show()` 显示，当前脚本**不会将图像保存到磁盘**。如需导出，可在 `plt.show()` 前加入 `plt.savefig("heatmap.png", dpi=300, bbox_inches="tight")` 之类的调用。

### 2. 统计显著性检验

`Precision test and randomization test.py` 读取一个由 `(Acc_CoT, Acc_no)` 准确率对组成的字典，并对每个任务执行两项检验：

1. **单侧 Fisher 精确检验。** 根据脚本中的准确率构造 2 × 2 的成功/失败列联表，再用 `scipy.stats.fisher_exact(table, alternative="greater")` 检验。
2. **针对 `w` 的随机化检验。** 将任务结果表示为二元数组，每组条件有 `n = 100` 个观测。对处理标签进行 `10,000` 次随机重排，每次重排都重新计算 `w`；`p_rand` 是置换后的 `w` 大于或等于观测 `w` 的比例。

脚本使用 `np.random.seed(42)`、`n_sample = 200` 和 `n_perm = 10_000`。它会打印包含任务、两个 p 值及显著性标记的表格。星号采用未经校正的原始阈值：`*** p < 0.001`、`** p < 0.01`、`* p < 0.05`，否则为 `ns`。

#### 脚本的输入与运行结果

下表是在全新的 Python 3.13 环境中运行当前脚本得到的输出。`w` 列根据脚本中的准确率输入计算；除 `w` 外，各数值按脚本的格式保留四位小数。

| 任务 | `Acc_no` | `Acc_CoT` | `w` | `p_exact` | `p_rand` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `LastLetter` | 10.0% | 85.0% | 7.50 | 0.0000 | 0.0000 |
| `CircuitValue` | 15.0% | 95.0% | 5.33 | 0.0000 | 0.0000 |
| `5×5 Multiplication` | 1.9% | 96.4% | 49.74 | 0.0000 | 0.0000 |
| `MultiArith` | 20.0% | 80.0% | 3.00 | 0.0000 | 0.0000 |
| `CoinFlip` | 50.0% | 95.0% | 0.90 | 0.0000 | 0.0000 |
| `GSM8K` | 35.4% | 65.9% | 0.86 | 0.0000 | 0.0000 |
| `AQuA` | 40.0% | 58.0% | 0.45 | 0.0117 | 0.0051 |
| `GSM8K-Aug` | 17.0% | 21.9% | 0.29 | 0.2946 | 0.1836 |
| `Parity` | 50.0% | 95.0% | 0.90 | 0.0000 | 0.0000 |
| `Llama-3-8B Arithmetic` | 42.0% | 80.0% | 0.90 | 0.0000 | 0.0000 |

`0.0000` 表示数值低于四位小数的显示精度，并不意味着概率一定恰好为零。在 10,000 次置换下，非零 Monte Carlo p 值的最小取值为 `0.0001`；脚本直接采用未作校正的比例 `count / n_perm`，当没有模拟统计量达到观测值时打印 `0.0000`。

## 快速开始

### 环境要求

- Python 3.13（以上结果使用该版本复现）
- `numpy`
- `pandas`
- `scipy`
- `matplotlib`
- `seaborn`

### 安装与运行

```bash
git clone https://github.com/Htian-66/CoT.git
cd CoT

python -m venv .venv

# Windows（PowerShell）
.venv\Scripts\Activate.ps1

# macOS / Linux
# source .venv/bin/activate

python -m pip install numpy pandas scipy matplotlib seaborn

# 使用交互式窗口显示热图
python Heatmap.py

# 运行 Fisher 精确检验和随机化检验
python "Precision test and randomization test.py"
```

如果 PowerShell 阻止运行激活脚本，请先用 `.venv\Scripts\python.exe -m pip install numpy pandas scipy matplotlib seaborn` 安装依赖，然后直接运行 `.venv\Scripts\python.exe Heatmap.py` 和 `.venv\Scripts\python.exe "Precision test and randomization test.py"`。

`Heatmap.py` 需要图形化的 Matplotlib 后端才能弹出窗口。在无显示环境（headless）中，可设置 `MPLBACKEND=Agg` 进行非交互运行；此时 `plt.show()` 不产生显示，如需输出图像，请先调用 `plt.savefig(...)`。

### 修改输入

脚本是自包含的，不接受命令行参数：

- 修改 `Heatmap.py` 中的 `data` 列表（或对应的 `index` 和 `columns`）即可更改矩阵。
- 修改 `Precision test and randomization test.py` 中的 `tasks_acc` 即可更改准确率；文件顶部的 `n_sample`、`n_perm` 或随机种子也可用于调整检验设置。

## 可复现性说明与局限

这些脚本是精简的研究产物，并非完整的基准测试框架。解读或扩展结果时，请注意以下几点：

- **汇总且经过四舍五入的输入。** 仓库不包含原始逐样本预测。`Precision test and randomization test.py` 使用 `n_sample = 200`（每个任务 100 条 CoT 观测和 100 条基线观测），并通过整数截断把四舍五入后的准确率转换为二元结果。因此，其中的 Fisher 和置换检验 p 值是基于约 200 条观测的近似数据重新计算的，并非使用原始评测样本量。
- **并非论文中的每个 p 值都能复现。** 运行当前脚本得到 `GSM8K-Aug` 的 `p_exact = 0.2946`、`p_rand = 0.1836`（`ns`），而论文表 2 报告的 `p = 0.02`。脚本中 `AQuA` 的 Fisher p 值（`0.0117`）与论文一致，随机化 p 值为 `0.0051`。对于大多数任务，脚本中的两项检验都强烈拒绝单侧原假设。
- **多重比较。** 论文的方法部分提到了多重比较校正，但当前脚本输出的是原始 p 值和原始星号标记，没有计算校正后的 p 值。因此不能假定其结果已经过校正。
- **论文与代码中 `CircuitValue` 的输入不同。** 论文表 2 列出的是 `10% → 85%`，却同时标注 `w = 5.3`；热图和检验脚本实际使用的都是 `15% → 95%`，对应 `w ≈ 5.33`。上文的任务级结果表以脚本实际使用的数值为准。
- **Monte Carlo 与舍入。** `p_rand` 是基于 10,000 次置换和固定随机种子的经验比例，其最小非零取值为 `0.0001`。打印为 `0.0000` 的数值不能当作精确的零；如果改变置换次数或随机数生成器，Monte Carlo 结果也可能发生变化。
- **稀疏的理论—任务矩阵。** 热图只包含 13 个已填入的理论—任务组合。未着色单元格表示缺少对应结果，而不是测得的零值；各理论的平均值也不应被解释为样本量相同的受控比较。
- **描述性范围。** 本仓库没有实现提示词生成、大模型推理、准确率评测或因果干预。论文结论建立在所汇总的准确率数据之上。

## 引用

如果使用本代码或任务—理论地图，请引用配套论文：

```bibtex
@misc{zhang2026theoreticalmap,
  author = {Youtian Zhang},
  title  = {Theoretical Map of Thought Chains: Evaluating Explanatory Power Based on Task-Theory Matching},
  year   = {2026}
}
```

## 许可证

本仓库中的源代码依据 [MIT License](LICENSE) 发布。论文正文与图表的著作权仍归作者所有。
