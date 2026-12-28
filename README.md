# CoT: Theoretical Map of Thought Chains

**Evaluating Explanatory Power Based on Task–Theory Matching**

This repository contains the analysis and visualization scripts accompanying the paper **“Theoretical Map of Thought Chains: Evaluating Explanatory Power Based on Task-Theory Matching”** by Youtian Zhang (School of Mathematics and Physics, University of Science and Technology Beijing).

The project compares six explanations of why Chain-of-Thought (CoT) prompting helps large language models (LLMs), using a common effect-size metric across ten reasoning tasks. The central idea is that the explanatory power of a CoT theory depends on how well it matches the task.

> **Scope.** The scripts analyze aggregate accuracies already reported in the paper and its cited sources. The numerical inputs are embedded directly in the Python files. This repository does not train or query LLMs, and it does not contain prompts, model generations, or raw benchmark datasets.

## Key findings

The paper reports four main conclusions:

- **CoT is not explained by a single mechanism.** Its explanatory pattern is task-dependent.
- **Expressiveness / complexity theory (A1)** best explains gains on tasks with high parallel difficulty, such as `CircuitValue` and `LastLetter`, where the relative improvement is especially large.
- **Statistical learning theory (A2)** is the most consistent account for real-world mathematical reasoning tasks such as `GSM8K` and `AQuA`, supporting the view of intermediate steps as additional supervisory signals.
- **Cognitive heuristic theory (A5)** remains relevant when no demonstrations are available: the paper reports an improvement of approximately `w ≈ 0.90` in zero-shot settings.

The paper's holistic ranking by mean relative improvement rate is shown below. It is a descriptive summary of the populated theory–task entries, not a controlled estimate of which theory is universally best.

| Rank | Theory | Mean `w` reported in the paper |
| --- | --- | ---: |
| 1 | A5 — Cognitive Heuristic Theory | 4.20 |
| 2 | A1 — Expressiveness / Complexity Theory | 4.18 |
| 3 | A3 — Optimization Dynamics | 3.00 |
| 4 | A6 — Information Theory | 0.88 |
| 5 | A2 — Statistical Learning Theory | 0.66 |
| 6 | A4 — Implicit Vertical Reasoning | 0.29 |

A4 is treated separately in the paper because its value of `49.7` on `5×5 Multiplication` is much larger than every other entry. The ranking is intended to be read together with the task–theory map, not as a universal ordering.

For task-level results, the paper's Table 2 reports `p < 0.0001` for eight tasks (`LastLetter`, `CircuitValue`, `Llama-3-8B Arithmetic`, `MultiArith`, `CoinFlip`, `GSM8K`, `5×5 Multiplication`, and `Parity`), `p = 0.0117` for `AQuA`, and `p = 0.02` for `GSM8K-Aug`. The bundled test script is a simplified reconstruction from rounded accuracies; its output is documented separately in [Statistical significance test](#2-statistical-significance-test) and differs from the paper for `GSM8K-Aug`.

## Repository contents

| File | Purpose |
| --- | --- |
| [`Heatmap.py`](Heatmap.py) | Builds and displays the annotated theory × task heatmap for the 13 populated `w` values. |
| [`Precision test and randomization test.py`](Precision%20test%20and%20randomization%20test.py) | Computes one-sided Fisher exact tests and a 10,000-permutation randomization test for the ten task accuracies. Despite the word “Precision” in the filename, the script implements significance tests. |
| [`LICENSE`](LICENSE) | MIT License for the code. |
| [`.gitignore`](.gitignore) | Standard Python ignore rules. |

## Research framework

### Six theories of CoT

The identifiers below are the same ones used in `Heatmap.py` and in the paper.

| ID | Theoretical perspective | Core claim |
| --- | --- | --- |
| A1 | Expressiveness / Complexity | CoT adds serial computation steps, letting Transformers solve problems beyond their parallel-computation limits (e.g. `TC⁰`/`AC⁰`). |
| A2 | Statistical Learning | Intermediate steps provide additional supervisory signals and improve sample efficiency. |
| A3 | Optimization Dynamics | CoT stabilizes gradient paths and smooths the optimization landscape. |
| A4 | Implicit Vertical Reasoning | CoT works through implicit vertical reasoning in the model's hidden states. |
| A5 | Cognitive Heuristic / Inspiration | CoT elicits a slower, “System 2”-like reasoning process and improves reliability. `Heatmap.py` labels this row “Cognitive Inspiration”. |
| A6 | Information Theory | Each CoT step should provide information gain toward the final answer. |

### Tasks and evidence

The analysis covers ten tasks: six labeled synthetic reasoning tasks and four labeled authentic tasks, including real-world mathematical reasoning benchmarks such as `GSM8K`, `AQuA`, `GSM8K-Aug`, and `Llama-3-8B Arithmetic`. The input accuracies are taken from the paper's cited reports and are hard-coded as rounded decimals in both scripts.

### Relative improvement rate

The central metric is the **relative improvement rate**:

$$
w = \frac{\mathrm{Acc}_{\mathrm{CoT}} - \mathrm{Acc}_{\mathrm{no}}}{\mathrm{Acc}_{\mathrm{no}}}
$$

Here `Acc_no` is accuracy without CoT and `Acc_CoT` is accuracy with CoT. For example, an increase from 10% to 85% gives `w = (0.85 − 0.10) / 0.10 = 7.5`. The metric is dimensionless, so results can be compared across tasks with different baseline difficulties. A value such as `w = 7.5` means a 750% relative gain over the baseline—not a gain of 7.5 percentage points.

The paper uses this metric for a horizontal comparison of explanatory theories rather than as a replacement for absolute accuracy.

## Methods

### 1. Task–theory heatmap

`Heatmap.py` arranges the reported `w` values into a sparse 6 × 10 matrix and renders it with Seaborn.

- Rows are the six theories `A1`–`A6`.
- Columns are the ten tasks: `Circuit`, `GSM8K`, `5×5 Multiplication`, `CoinFlip`, `MultiArith`, `AQuA`, `GSM8K-Aug`, `LastLetter`, `Parity`, and `Llama-3-8B Arithmetic`.
- Only **13 of the 60** cells have a reported value:

| Theory | Populated entries in `Heatmap.py`: task = `w` |
| --- | --- |
| A1 — Expressiveness | `Circuit` = 5.3; `MultiArith` = 3.0; `LastLetter` = 7.5; `Parity` = 0.90 |
| A2 — Statistical Learning | `GSM8K` = 0.86; `AQuA` = 0.45 |
| A3 — Optimization Dynamics | `MultiArith` = 3.0 |
| A4 — Implicit Vertical Reasoning | `5×5 Multiplication` = 49.7; `GSM8K-Aug` = 0.29 |
| A5 — Cognitive Inspiration | `CoinFlip` = 0.90; `LastLetter` = 7.5 |
| A6 — Information Theory | `GSM8K` = 0.86; `Llama-3-8B Arithmetic` = 0.90 |

Missing combinations are **masked and shown in gray**; they are not treated as zero. Internally, the script temporarily replaces `NaN` with `-999` so that Seaborn can draw the matrix, then uses a boolean mask to hide those cells. The color scale uses the original data minimum and maximum and a `YlGnBu` palette with a gray entry for missing cells. Each cell is annotated with `w` to two decimal places.

The figure is displayed with `plt.show()` and is **not saved to disk** by the current script. To export it, add a call such as `plt.savefig("heatmap.png", dpi=300, bbox_inches="tight")` immediately before `plt.show()`.

### 2. Statistical significance test

`Precision test and randomization test.py` reads a dictionary of `(Acc_CoT, Acc_no)` pairs and performs two checks for each task:

1. **One-sided Fisher exact test.** The rounded accuracies are converted to a 2 × 2 success/failure table and tested with `scipy.stats.fisher_exact(table, alternative="greater")`.
2. **Randomization test for `w`.** The task outcomes are represented by binary arrays with `n = 100` observations per condition. Treatment labels are shuffled `10,000` times, `w` is recomputed for every shuffle, and `p_rand` is the fraction of permuted values greater than or equal to the observed `w`.

The script uses `np.random.seed(42)`, `n_sample = 200`, and `n_perm = 10_000`. It prints a table with the task, two p-values, and significance labels. The star convention is raw and uncorrected: `*** p < 0.001`, `** p < 0.01`, `* p < 0.05`, otherwise `ns`.

#### Inputs and output of the bundled script

The table below is the output produced by running the current script in a fresh Python 3.13 environment. The `w` column is computed from the script's accuracy inputs. Values are shown to four decimal places, as printed by the script.

| Task | `Acc_no` | `Acc_CoT` | `w` | `p_exact` | `p_rand` |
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

`0.0000` means the value is below four-decimal display precision, not that the probability is necessarily exactly zero. For the permutation test, the smallest non-zero Monte Carlo p-value with 10,000 permutations is `0.0001`; the script uses the uncorrected proportion `count / n_perm` and reports `0.0000` when no simulated statistic reaches the observed value.

## Getting started

### Requirements

- Python 3.13 (the environment used to reproduce the results above)
- `numpy`
- `pandas`
- `scipy`
- `matplotlib`
- `seaborn`

### Installation and usage

```bash
git clone https://github.com/Htian-66/CoT.git
cd CoT

python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# macOS / Linux
# source .venv/bin/activate

python -m pip install numpy pandas scipy matplotlib seaborn

# Display the heatmap in an interactive window
python Heatmap.py

# Run the Fisher exact and randomization tests
python "Precision test and randomization test.py"
```

If PowerShell blocks the activation script, run `.venv\Scripts\python.exe Heatmap.py` and `.venv\Scripts\python.exe "Precision test and randomization test.py"` directly after installing the packages with `.venv\Scripts\python.exe -m pip install numpy pandas scipy matplotlib seaborn`.

`Heatmap.py` needs a graphical Matplotlib backend to open its window. On a headless machine, set `MPLBACKEND=Agg` for a non-interactive run; `plt.show()` is then a no-op, so export the figure with `plt.savefig(...)` first if an image is needed.

### Changing the inputs

The scripts are self-contained and take no command-line arguments:

- Edit the `data` list (or its `index` and `columns`) in `Heatmap.py` to change the matrix.
- Edit `tasks_acc` in `Precision test and randomization test.py` to change accuracies, and adjust `n_sample`, `n_perm`, or the random seed at the top of that file to change the test settings.

## Reproducibility notes and limitations

The scripts are compact research artifacts, not a complete benchmark harness. Keep the following points in mind when interpreting or extending the results:

- **Aggregate and rounded inputs.** The repository contains no raw per-example predictions. `Precision test and randomization test.py` uses `n_sample = 200` (100 CoT and 100 baseline observations per task) and integer truncation to construct binary outcomes from rounded accuracies. The Fisher and permutation p-values are therefore recalculated for an approximate 200-observation dataset, not for the original evaluation sample sizes.
- **Not every published p-value is reproduced.** Running the current test script gives `p_exact = 0.2946` and `p_rand = 0.1836` (`ns`) for `GSM8K-Aug`, whereas the paper's Table 2 reports `p = 0.02` for that task. The script's `AQuA` Fisher p-value (`0.0117`) matches the paper; its randomization p-value is `0.0051`. For most tasks both tests strongly reject the one-sided null in the script.
- **Multiple comparisons.** The paper's methodology mentions a multiple-comparison correction, but the current script prints raw p-values and raw star labels; it does not compute adjusted p-values. No correction should be assumed from its output.
- **Different `CircuitValue` inputs across the paper and code.** Table 2 of the paper lists `10% → 85%` while pairing it with `w = 5.3`; both the heatmap and the test script use `15% → 95%`, which gives `w ≈ 5.33`. The task-level table above follows the values actually used by the script.
- **Monte Carlo and rounding.** `p_rand` is an empirical proportion based on 10,000 permutations and a fixed seed, so its resolution is `0.0001`. Values printed as `0.0000` must not be read as exact zeros, and Monte Carlo results can vary if the number of permutations or the random-number generator is changed.
- **Sparse theory–task matrix.** The heatmap covers only the 13 populated pairs. Uncolored cells are missing associations rather than measured zeros, and the reported theory averages should not be interpreted as controlled comparisons across equally sampled tasks.
- **Descriptive scope.** The repository does not implement prompt generation, LLM inference, accuracy evaluation, or causal interventions. The conclusions are at the level of the aggregate accuracies assembled in the accompanying paper.

## Citation

If you use this code or the task–theory map, please cite the accompanying paper:

```bibtex
@misc{zhang2026theoreticalmap,
  author = {Youtian Zhang},
  title  = {Theoretical Map of Thought Chains: Evaluating Explanatory Power Based on Task-Theory Matching},
  year   = {2026}
}
```

## License

The source code in this repository is released under the [MIT License](LICENSE). The paper text and figures remain the author's scholarly work.
