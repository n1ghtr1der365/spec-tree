<div align="center">

# SPECTREE

### Online Adaptive Hardware-Optimal Tree Speculative Decoding via Exact Tree DP & Native CUDA Graphs

[![GPU](https://img.shields.io/badge/GPU-RTX%204060%20Laptop%20(8%20GB)-0ea5e9?style=for-the-badge)]()
[![Models](https://img.shields.io/badge/Models-SmolLM2%20%2B%20Qwen2.5%20(BF16)-8b5cf6?style=for-the-badge)]()
[![Speedup](https://img.shields.io/badge/20--Prompt%20Mean-2.01%C3%97%20vs%20Eager%20%7C%20%231%20Overall-10b981?style=for-the-badge)]()
[![Zero Compiler](https://img.shields.io/badge/Runtime-Pure%20PyTorch%20CUDAGraph%20(Zero%20gcc)-f59e0b?style=for-the-badge)]()
[![License](https://img.shields.io/badge/License-Non--Commercial%20Attribution-64748b?style=for-the-badge)](LICENSE)

<br/>

<img src="media/spectree_architecture.png" alt="SpecTree Architecture Overview" width="100%"/>

</div>

---

**SpecTree** accelerates autoregressive LLM inference on a consumer 8 GB GPU (**NVIDIA RTX 4060 Laptop GPU**) with **zero weight changes**, **zero custom CUDA/Triton kernels**, and **zero C compiler dependencies**. Across a controlled **20-prompt, 4-regime benchmark** (`Code`, `Math`, `Prose`, `Mixed`) on `SmolLM2-135M → 1.7B`, **4-Tier Online Adaptive SpecTree** ranks **#1 overall (`81.7 tok/s`, 95% CI `[76.6, 86.9]`)** — **`2.01×` faster than Eager PyTorch AR** and **`1.45×` faster than CUDA-Graph AR** — and generalizes directly to a second architecture (**`Qwen2.5-0.5B → 1.5B`**, 151k vocab), ranking **#1 overall again (`71.8 tok/s`, `1.97×` vs. Eager)**.

> [!NOTE]
> **Research & Engineering Workflow:** Developed using an AI-assisted research and verification workflow with exact standalone mathematical checks (`Exact Tree DP == Max-Heap == Brute-Force` to `< 1e-12`, 50,000-trial Monte Carlo lossless rejection-sampling verification, and live FP32 exactness gates). All benchmarks are reproducible from scratch on a single 8 GB GPU; see [Honest Findings & Limitations](#honest-findings--limitations).

---

## How It Works (30-Second Overview)

1. **Why normal LLM decoding wastes GPU compute:** Generating 1 token at a time is memory-bandwidth bound. On an RTX 4060 Laptop GPU, verifying **32 candidate tokens in parallel** with `SmolLM2-1.7B` takes **`18.05 ms`** vs. **`16.84 ms`** for 1 token (**only `+7.2%` latency for `32×` more tokens**).
2. **Fixing the 30-layer draft bottleneck:** In eager PyTorch, the tiny 30-layer draft model (`SmolLM2-135M`) spent `21.81 ms/step` purely in Python kernel-launch overhead. Capturing PyTorch's native **`torch.cuda.CUDAGraph()` + `StaticCache`** with **GPU-resident 2D tree masks** cuts draft latency **`5.3×`** to **`4.07 ms`** for up to 8 parallel draft nodes — with **zero `gcc` or Triton compilation**.
3. **Exact Tree DP + Online Adaptive Switching:** Different tasks want different verification tree shapes (boilerplate **Code** wants a pure linear chain, structured **Math** wants a *deep/balanced* tree, uncertain **Prose** wants a *wide, shallow* tree). SpecTree builds a 4-tier hardware-optimal portfolio (`Ultra Linear d=6`, `Deep`, `Balanced`, `Wide`) via Exact Tree DP, pre-captures their CUDA Graphs once, and uses an **online EWMA acceptance estimator** to hot-swap trees mid-generation in **`< 0.01 ms`**.

---

## Live Side-by-Side Telemetry Demo (140-Token Mixed-Regime Prompt)

*Real-time race on an RTX 4060 Laptop GPU (`SmolLM2-135M → 1.7B`, pure BF16, 3.57 GB peak VRAM). **Left:** Standard Eager PyTorch AR (`40.6 tok/s`). **Right:** **Adaptive SpecTree** (`80.8 tok/s`) streaming the exact same response while its online EWMA controller hot-swaps verification trees (`WIDE ↔ BALANCED ↔ DEEP`) in real time.*

<div align="center">
  <img src="media/demo_spectree_live.gif" alt="Standard PyTorch AR vs Online Adaptive SpecTree live telemetry" width="96%"/>
</div>

---

## Controlled 20-Prompt Benchmark (4 Regimes × 5 Prompts × 96 Tokens)

All 7 methods evaluated on the exact same 20 prompts (`5 Code`, `5 Math`, `5 Prose`, `5 Mixed-Regime`) on an RTX 4060 Laptop GPU (`SmolLM2-135M → SmolLM2-1.7B`, BF16, `StaticCache`). **95% CIs** computed via 2,000-resample bootstrap (`results/suite_20prompt.json`).

| Method | Code `tok/s` | Math `tok/s` | Prose `tok/s` | Mixed `tok/s` | **Overall 20-Prompt `tok/s` `[95% CI]`** | Mean Acc/Step | vs. Eager AR | vs. CG-AR |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| **`Adaptive SpecTree v1.1` (4-Tier)** | **`87.6`** | **`79.8`** | **`77.0`** | `82.6` | **`81.7`** `[76.6, 86.9]` | `4.06` | **`2.01×`** | **`1.45×`** |
| `Adaptive SpecTree v1.0` (3-Tier) | `86.0` | `79.4` | `74.4` | `79.8` | `79.9` `[75.6, 84.3]` | `4.12` | `1.97×` | `1.42×` |
| `Linear Chain (d=5)` | `84.5` | `73.8` | `60.0` | **`84.0`** | `75.6` `[69.1, 82.0]` | `3.42` | `1.86×` | `1.34×` |
| `Static Wide DP (N=24, D=3)` | `76.4` | `75.4` | `72.4` | `76.5` | `75.2` `[72.9, 77.4]` | `3.48` | `1.85×` | `1.34×` |
| `Static Deep DP (N=24, D=6)` | `82.4` | `76.7` | `61.4` | `79.8` | `75.1` `[69.5, 80.7]` | **`4.54`** | `1.85×` | `1.33×` |
| `Balanced Tree (2×3, N=15)` | `76.7` | `75.1` | `68.9` | `76.9` | `74.4` `[71.4, 77.2]` | `3.24` | `1.83×` | `1.32×` |
| `CUDAGraph AR (k=1)` | `55.7` | `56.4` | `56.6` | `56.6` | `56.3` `[56.0, 56.6]` | `1.00` | `1.39×` | `1.00×` |
| `Eager PyTorch AR (k=1)` | `40.2` | `40.4` | `40.3` | `41.3` | `40.6` `[40.2, 40.9]` | `1.00` | `1.00×` | `0.72×` |

### Empirical Highlights
- **#1 Overall & #1 on Code, Math, and Prose:** Online adaptation avoids the sharp off-domain collapse of static methods — `Linear (d=5)` drops to `60.0 tok/s` on Prose (as low as `48.5 tok/s` on individual prompts, *slower than `CUDAGraph AR`*!), and `Static Deep DP` drops to `61.4 tok/s`, whereas `Adaptive SpecTree v1.1` holds **`77.0 tok/s`** (`+28%` over Linear).
- **Mathematical Verification (`8/8` CPU tests + GPU gate):**
  - **Tree Optimality:** `solve_tree_dp_fixed == solve_tree_heap_fixed == brute_force_global_optimum` to `< 1e-12` (`tests/test_cpu_core.py`); Simulated Annealing (`optimize_tree_sa`) matches Exact DP to `99.7%–100.0%`.
  - **Lossless Greedy Verification:** 100% token-for-token exact equivalence with autoregressive decoding in FP32 (`FP32 linear exact: True`, `balanced exact: True`) and on Code/Prose in BF16.
  - **Lossless Stochastic Sampling ($T > 0$):** Exact Leviathan / SpecInfer vector-residual rejection sampling (`verify_tree_stochastic`) verified over 50,000 Monte Carlo trials with Total Variation Distance `< 0.01`.

---

## Figures

### 1. RTX 4060 Memory-Bandwidth Plateau & 5.3× Draft Speedup
<div align="center">
  <img src="figures/fig1_rtx4060_latency_plateau.png" alt="RTX 4060 Latency Plateau and 5.3x Draft Speedup" width="96%"/>
</div>

### 2. Hardware-Optimal DP Verification Tree Portfolio
<div align="center">
  <img src="figures/fig2_domain_optimal_trees.png" alt="Exact-DP Verification Tree Portfolio" width="96%"/>
</div>

### 3. 20-Prompt Statistical Ablation (Mean & 95% Bootstrap CIs)
<div align="center">
  <img src="figures/fig3_suite_20prompt_ci.png" alt="20-Prompt Statistical Ablation with 95% Bootstrap CIs" width="96%"/>
</div>

### 4. Online Adaptive Controller Trace (140-Token Mixed-Regime Prompt)
<div align="center">
  <img src="figures/fig4_adaptive_online_trace.png" alt="Online Adaptive Controller Trace" width="96%"/>
</div>

### 5. Cross-Architecture Generalization (`Qwen2.5`) & Live GPU Stochastic Sampling ($T = 0.7$)
*Left: On **`Qwen2.5-0.5B → Qwen2.5-1.5B`** (151k vocab, 3× param ratio), 4-Tier `Adaptive SpecTree` ranks **#1 overall (`71.8 tok/s`, `1.97×` vs. Eager)** and rescues Prose from `Linear (d=5)`'s collapse (`42.6 → 56.4 tok/s`, `+32%`). Right: Live GPU lossless rejection sampling ($T = 0.7$) beats `CUDAGraph AR` on **4/4 regimes** (`57.7–63.9` vs. `56.1–57.0 tok/s`).*
<div align="center">
  <img src="figures/fig5_v1_1_generalization.png" alt="Qwen2.5 Cross-Architecture Generalization and Live GPU T=0.7 Stochastic Sampling" width="96%"/>
</div>

---

## Honest Findings & Limitations

1. **Mixed-Regime Linear Chain Nuance:** On the 5 `Mixed` prompts, adding the `ultra` (`Linear d=6`) tier in `v1.1` lifted `Adaptive SpecTree` from `79.8` to `82.6 tok/s`, closing most of the gap to static `Linear (d=5)` (`84.0 tok/s`), which still edges out by `~1.7%` on prompts that shift quickly into predictable boilerplate without paying switching latency.
2. **BF16 GEMV-vs-GEMM Rounding:** On 1 of 3 exactness prompts (`Math`, token 33), a near-tie logit flips greedy `argmax` in BF16 due to 1-ULP rounding between `q=1` (GEMV) and `q=N` (GEMM). Running the exact same tree verifier in **FP32** yields **100% token-for-token exact equivalence**.
3. **Methodological Scope:** Tree DP (Sequoia), residual rejection sampling (Leviathan et al.), and CUDA Graphs are established techniques; the contribution here is empirical and systems-oriented—combining exact hardware-profiled DP tree portfolios with zero-compiler CUDA-Graph hot-swapping and online EWMA switching on an 8 GB consumer GPU.
4. **Hardware & Model Scope:** Evaluated on an RTX 4060 Laptop GPU (8 GB) across two model families (`SmolLM2-135M → 1.7B` and `Qwen2.5-0.5B → 1.5B`, `StaticCache`, `max_cache_len=512`).

---

## Repository Structure & Quickstart

```text
spec_tree/
├── LICENSE                        # Non-Commercial Attribution License (Copyright 2026 n1ghtr1der)
├── pyproject.toml                 # Isolated Python/PyTorch dependencies (zero system changes)
├── src/
│   ├── tree_optimizer.py          # Exact Tree DP, O(N log N) Max-Heap, Simulated Annealing, baselines
│   ├── tree_mask.py               # 2D causal tree masks, greedy & lossless stochastic (T>0) verifiers
│   ├── tree_decoder.py            # Eager DynamicCache tree decoder & empirical acceptance profiler
│   ├── cudagraph_decoder.py       # GPU-resident masks, CUDAGraphRunner, AdaptiveTreeController
│   └── profiler.py                # Eager RTX 4060 T(k) latency profiler
├── tests/
│   ├── test_cpu_core.py           # 8/8 pure-CPU unit tests (DP==Heap==BF, stochastic TV<0.01, adaptive)
│   └── verify_exact.py            # Live SmolLM2 exactness gate & acceptance profiler
├── scripts/
│   ├── profile_compiled.py        # Native CUDAGraph + StaticCache latency profiler
│   ├── run_full_suite.py          # 20-prompt statistical benchmark (95% CIs) + live trace recorder
│   ├── run_v1_1_suite.py          # 4-tier adaptive + live GPU T=0.7 + Qwen2.5 generalization suite
│   ├── plot_results.py            # Generates figures/fig1..fig5.png (CPU-only)
│   ├── make_demo_gif.py           # Renders media/demo_spectree_live.gif (CPU-only)
│   └── make_arch_diagram.py       # Renders media/spectree_architecture.png (CPU-only)
├── results/                       # Raw JSON hardware profiles, 20-prompt suite, and live trace
├── figures/                       # Publication-grade figures
└── media/                         # Architecture overview & animated live telemetry GIF
```

```bash
# 1. Pure-CPU CS unit tests (0% GPU)
pytest tests/test_cpu_core.py -v

# 2. Hardware profiling (8 GB NVIDIA GPU)
python -m src.profiler --device cuda --out results/gpu_profile.json
python -m scripts.profile_compiled

# 3. Full 20-prompt benchmark, v1.1 generalization suite, figures, and animated GIF
python -m scripts.run_full_suite
python -m scripts.run_v1_1_suite
python -m scripts.plot_results
python -m scripts.make_demo_gif
```

---

## Acknowledgments & References

- **Models:** [`HuggingFaceTB/SmolLM2-135M`](https://huggingface.co/HuggingFaceTB/SmolLM2-135M), [`HuggingFaceTB/SmolLM2-1.7B`](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B), [`Qwen/Qwen2.5-0.5B`](https://huggingface.co/Qwen/Qwen2.5-0.5B), and [`Qwen/Qwen2.5-1.5B`](https://huggingface.co/Qwen/Qwen2.5-1.5B) (Apache-2.0).
- **Frameworks & Libraries:** [PyTorch](https://pytorch.org/) (`torch.cuda.CUDAGraph`), [HuggingFace Transformers](https://github.com/huggingface/transformers) (`StaticCache`, `DynamicCache`), NumPy, Matplotlib, Pillow, and pytest.
- **Foundational Literature:**
  - Leviathan, Kalman, & Matias (2023), *Fast Inference from Transformers via Speculative Decoding* (`arXiv:2211.17192`).
  - Miao et al. (2024), *SpecInfer: Accelerating Generative Large Language Model Serving with Tree-based Speculative Inference and Verification* (`arXiv:2305.09781`).
  - Chen et al. (2024), *Sequoia: Scalable, Robust, and Hardware-aware Speculative Decoding* (`arXiv:2402.12374`).

## License & Citation

Copyright © 2026 **n1ghtr1der**. Released under the [SpecTree Non-Commercial Attribution License](LICENSE) — free for personal, educational, and non-commercial research with attribution; commercial use requires written permission (contact via GitHub Issues).

```bibtex
@misc{n1ghtr1der2026spectree,
  author       = {n1ghtr1der},
  title        = {SpecTree: Online Adaptive Hardware-Optimal Tree Speculative Decoding via Exact Tree DP and Native CUDA Graphs},
  year         = {2026},
  howpublished = {\url{https://github.com/n1ghtr1der365/spec-tree}}
}
```
