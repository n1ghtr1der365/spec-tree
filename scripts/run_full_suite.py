"""20-Prompt Statistical Benchmark Suite & Live Telemetry Recorder for SpecTree v1.0.

Evaluates 7 methods across 20 prompts (5 Code, 5 Math, 5 Prose, 5 Mixed-Regime)
with 95% bootstrap confidence intervals, plus records a 160-token Mixed-Regime
real-time trace for the side-by-side animated telemetry GIF.

Includes a small 15 ms breather between runs so Windows UI stays silky-smooth.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.cudagraph_decoder import (
    AdaptiveTreeController,
    CUDAGraphRunner,
    compile_tree_plan,
    generate_adaptive_spec_tree_cg,
    generate_autoregressive_cg,
    generate_spec_tree_cg,
    prepare_plan_graphs,
)
from src.tree_decoder import generate_autoregressive
from src.tree_optimizer import (
    build_balanced_tree,
    build_linear_chain,
    optimize_tree_hardware_dp,
)

PROMPT_SUITE: dict[str, list[str]] = {
    "code": [
        "def merge_sort(arr: list[int]) -> list[int]:\n    \"\"\"Return a new sorted list using merge sort.\"\"\"\n",
        "def binary_search(nums: list[int], target: int) -> int:\n    \"\"\"Return index of target in sorted list nums, or -1.\"\"\"\n",
        "def is_valid_parentheses(s: str) -> bool:\n    \"\"\"Check if brackets (), [], {} are balanced.\"\"\"\n",
        "def fibonacci_dp(n: int) -> int:\n    \"\"\"Compute the n-th Fibonacci number iteratively in O(n) time.\"\"\"\n",
        "def quick_sort(arr: list[int]) -> list[int]:\n    \"\"\"Sort a list of integers using quicksort.\"\"\"\n",
    ],
    "math": [
        "Theorem: There are infinitely many prime numbers.\nProof: Suppose for the sake of contradiction that",
        "Theorem: The square root of 2 is irrational.\nProof: Assume for contradiction that sqrt(2) = a/b where",
        "Proposition: For every positive integer n, 1 + 2 + ... + n = n(n+1)/2.\nProof by mathematical induction:",
        "Lemma: The sum of any two odd integers is always an even integer.\nProof: Let a and b be two odd integers.",
        "Theorem: In any group of 13 people, at least two share a birth month.\nProof: By the Pigeonhole Principle,",
    ],
    "prose": [
        "In the quiet mountain village above the valley, the winter wind carried",
        "Standing on the rain-slicked balcony of the old lighthouse, Mara watched the dark waves",
        "Inside the dusty corner of the university library, a leather-bound notebook lay open beside",
        "At dawn on the red plains of Mars, the solar panels slowly unfolded toward",
        "Across the silent tournament hall, the young chess player stared at the final endgame",
    ],
    "mixed": [
        "Explain how binary search works in two short sentences, then write a clean Python function `binary_search(arr, x)`:\n\nBinary search works by",
        "Briefly describe the idea of merge sort in plain English, then implement `merge_sort(arr)` in Python:\n\nMerge sort is a divide-and-conquer algorithm that",
        "First explain what a stack data structure is in everyday words, then write a Python class `Stack` with push and pop:\n\nA stack is a collection where",
        "Summarize Euclid's algorithm for greatest common divisor in two sentences, then write Python code for `gcd(a, b)`:\n\nEuclid's algorithm computes the GCD by",
        "Explain memoization in dynamic programming simply, then write a memoized Python function `fib(n)`:\n\nMemoization speeds up recursive functions by",
    ],
}


def bootstrap_ci(values: list[float], n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(arr.mean()), float(lo), float(hi)


def make_latency_interpolator(curve: dict[str, float]):
    xs = np.array(sorted(int(k) for k in curve.keys()), dtype=np.float64)
    ys = np.array([curve[str(int(x))] for x in xs], dtype=np.float64)

    def _fn(k: int) -> float:
        return float(np.interp(k, xs, ys))

    return _fn


def main() -> None:
    cg_profile = json.loads(Path("results/gpu_profile_cudagraph.json").read_text(encoding="utf-8"))
    accept_rates = json.loads(Path("results/acceptance_rates.json").read_text(encoding="utf-8"))
    target_lat = make_latency_interpolator(cg_profile["target_cudagraph_ms"])
    draft_ms = float(cg_profile["draft_cudagraph_ms"]["4"])

    target_id = "HuggingFaceTB/SmolLM2-1.7B"
    draft_id = "HuggingFaceTB/SmolLM2-135M"
    device = torch.device("cuda")
    dtype = torch.bfloat16

    print(f"[suite] Loading {target_id} + {draft_id} ({dtype}) on CUDA...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(target_id)
    target = AutoModelForCausalLM.from_pretrained(target_id, dtype=dtype).to(device).eval()
    draft = AutoModelForCausalLM.from_pretrained(draft_id, dtype=dtype).to(device).eval()

    target_runner = CUDAGraphRunner(target, max_cache_len=512)
    draft_runner = CUDAGraphRunner(draft, max_cache_len=512)

    # Build Hardware-Optimal DP Tree Portfolio from real RTX 4060 profile
    _, tree_deep = optimize_tree_hardware_dp(
        np.array(accept_rates["code"]), target_lat, draft_ms, max_budget=24, max_depth=6, max_branch=3
    )
    _, tree_bal = optimize_tree_hardware_dp(
        np.array(accept_rates["math"]), target_lat, draft_ms, max_budget=24, max_depth=4, max_branch=4
    )
    _, tree_wide = optimize_tree_hardware_dp(
        np.array(accept_rates["prose"]), target_lat, draft_ms, max_budget=24, max_depth=3, max_branch=4
    )

    plan_lin5 = compile_tree_plan("linear_d5", build_linear_chain(5), device, dtype)
    plan_bal23 = compile_tree_plan("balanced_2x3", build_balanced_tree(2, 3), device, dtype)
    plan_deep = compile_tree_plan("deep", tree_deep, device, dtype)
    plan_bal = compile_tree_plan("balanced", tree_bal, device, dtype)
    plan_wide = compile_tree_plan("wide", tree_wide, device, dtype)

    portfolio = {"deep": plan_deep, "balanced": plan_bal, "wide": plan_wide}

    # Pre-capture all CUDA Graphs once before benchmark
    target_runner.ensure_graph(1)
    for p in (plan_lin5, plan_bal23, plan_deep, plan_bal, plan_wide):
        prepare_plan_graphs(target_runner, draft_runner, p)

    print(
        f"[suite] Portfolio captured: deep(N={tree_deep.size},D={tree_deep.max_depth}), "
        f"balanced(N={tree_bal.size},D={tree_bal.max_depth}), wide(N={tree_wide.size},D={tree_wide.max_depth})",
        flush=True,
    )

    # Short warmup
    w_ids = tokenizer(PROMPT_SUITE["code"][0], return_tensors="pt").input_ids.to(device)
    _ = generate_autoregressive(target, w_ids, max_new_tokens=12)
    _ = generate_autoregressive_cg(target_runner, w_ids, max_new_tokens=12)
    _ = generate_spec_tree_cg(target_runner, draft_runner, plan_deep.tree, w_ids, max_new_tokens=12, plan=plan_deep)

    max_new = 96
    per_regime: dict[str, dict[str, list[dict[str, Any]]]] = {}

    for regime, prompts in PROMPT_SUITE.items():
        per_regime[regime] = {
            m: []
            for m in ("eager_ar", "cudagraph_ar", "linear_d5", "balanced_2x3", "static_deep", "static_wide", "adaptive_spectree")
        }
        print(f"\n[suite] === Regime: {regime.upper()} ({len(prompts)} prompts x {max_new} tok) ===", flush=True)

        for idx, prompt in enumerate(prompts):
            ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)

            st_eager = generate_autoregressive(target, ids, max_new_tokens=max_new)
            time.sleep(0.015)
            st_cg = generate_autoregressive_cg(target_runner, ids, max_new_tokens=max_new)
            time.sleep(0.015)
            st_lin5 = generate_spec_tree_cg(target_runner, draft_runner, plan_lin5.tree, ids, max_new, plan=plan_lin5)
            time.sleep(0.015)
            st_bal23 = generate_spec_tree_cg(target_runner, draft_runner, plan_bal23.tree, ids, max_new, plan=plan_bal23)
            time.sleep(0.015)
            st_deep = generate_spec_tree_cg(target_runner, draft_runner, plan_deep.tree, ids, max_new, plan=plan_deep)
            time.sleep(0.015)
            st_wide = generate_spec_tree_cg(target_runner, draft_runner, plan_wide.tree, ids, max_new, plan=plan_wide)
            time.sleep(0.015)
            res_adap = generate_adaptive_spec_tree_cg(
                target_runner, draft_runner, portfolio, ids, max_new,
                controller=AdaptiveTreeController(alpha=0.30, init_p0=0.75),
            )
            time.sleep(0.015)

            for name, st, extra in (
                ("eager_ar", st_eager, {}),
                ("cudagraph_ar", st_cg, {}),
                ("linear_d5", st_lin5, {}),
                ("balanced_2x3", st_bal23, {}),
                ("static_deep", st_deep, {}),
                ("static_wide", st_wide, {}),
                ("adaptive_spectree", res_adap.stats, {"switches": res_adap.tree_switches}),
            ):
                per_regime[regime][name].append(
                    {
                        "tok_per_s": round(st.tokens_per_sec, 2),
                        "acc_per_step": round(st.mean_accepted_per_step, 3),
                        "target_steps": st.target_steps,
                        **extra,
                    }
                )

            print(
                f"  p{idx+1}: Eager={st_eager.tokens_per_sec:5.1f} | CG-AR={st_cg.tokens_per_sec:5.1f} "
                f"| Lin5={st_lin5.tokens_per_sec:5.1f} | Deep={st_deep.tokens_per_sec:5.1f} "
                f"| Wide={st_wide.tokens_per_sec:5.1f} | Adap={res_adap.stats.tokens_per_sec:5.1f} "
                f"(sw={res_adap.tree_switches}, acc={res_adap.stats.mean_accepted_per_step:.2f})",
                flush=True,
            )

    # Aggregate 95% bootstrap CIs per regime + overall (all 20 prompts)
    summary: dict[str, Any] = {"regimes": {}, "overall": {}}
    all_methods = ("eager_ar", "cudagraph_ar", "linear_d5", "balanced_2x3", "static_deep", "static_wide", "adaptive_spectree")

    for regime in PROMPT_SUITE:
        summary["regimes"][regime] = {}
        for m in all_methods:
            tps_list = [r["tok_per_s"] for r in per_regime[regime][m]]
            acc_list = [r["acc_per_step"] for r in per_regime[regime][m]]
            mean_tps, lo, hi = bootstrap_ci(tps_list)
            summary["regimes"][regime][m] = {
                "mean_tps": round(mean_tps, 2),
                "ci95": [round(lo, 2), round(hi, 2)],
                "mean_acc": round(float(np.mean(acc_list)), 3),
            }

    for m in all_methods:
        tps_all = [r["tok_per_s"] for reg in PROMPT_SUITE for r in per_regime[reg][m]]
        acc_all = [r["acc_per_step"] for reg in PROMPT_SUITE for r in per_regime[reg][m]]
        mean_tps, lo, hi = bootstrap_ci(tps_all)
        summary["overall"][m] = {
            "mean_tps": round(mean_tps, 2),
            "ci95": [round(lo, 2), round(hi, 2)],
            "mean_acc": round(float(np.mean(acc_all)), 3),
        }

    # Record a 140-token Mixed-Regime live telemetry trace for the animated side-by-side GIF
    demo_prompt = PROMPT_SUITE["mixed"][0]
    demo_ids = tokenizer(demo_prompt, return_tensors="pt").input_ids.to(device)
    demo_max = 140

    # Record Eager AR timestamps (true real-time token stream)
    torch.cuda.synchronize()
    t0_e = time.perf_counter()
    e_out = target(input_ids=demo_ids, use_cache=True)
    e_cache = e_out.past_key_values
    e_tok = int(e_out.logits[0, -1].argmax(dim=-1).item())
    eager_stream: list[dict[str, Any]] = [{"t_ms": round((time.perf_counter() - t0_e) * 1000.0, 2), "tok": e_tok}]
    for _ in range(demo_max - 1):
        kv_len = e_cache.get_seq_length()
        inp = torch.tensor([[e_tok]], device=device, dtype=torch.long)
        pos = torch.tensor([[kv_len]], device=device, dtype=torch.long)
        e_out = target(input_ids=inp, position_ids=pos, cache_position=pos.squeeze(0), past_key_values=e_cache, use_cache=True)
        e_cache = e_out.past_key_values
        e_tok = int(e_out.logits[0, -1].argmax(dim=-1).item())
        torch.cuda.synchronize()
        eager_stream.append({"t_ms": round((time.perf_counter() - t0_e) * 1000.0, 2), "tok": e_tok})

    time.sleep(0.02)
    adap_demo = generate_adaptive_spec_tree_cg(
        target_runner,
        draft_runner,
        portfolio,
        demo_ids,
        max_new_tokens=demo_max,
        controller=AdaptiveTreeController(alpha=0.30, init_p0=0.72),
        record_trace=True,
    )

    demo_payload = {
        "prompt": demo_prompt,
        "eager_total_ms": eager_stream[-1]["t_ms"],
        "adaptive_total_ms": round(adap_demo.stats.elapsed_s * 1000.0, 2),
        "eager_tps": round(demo_max / (eager_stream[-1]["t_ms"] / 1000.0), 2),
        "adaptive_tps": round(adap_demo.stats.tokens_per_sec, 2),
        "adaptive_switches": adap_demo.tree_switches,
        "portfolio": {
            name: {
                "parents": list(p.tree.parents),
                "depths": list(p.tree.depths),
                "ranks": list(p.tree.ranks),
                "size": p.tree.size,
                "max_depth": p.tree.max_depth,
            }
            for name, p in portfolio.items()
        },
        "eager_stream": [
            {"t_ms": x["t_ms"], "text": tokenizer.decode([x["tok"]])} for x in eager_stream
        ],
        "adaptive_trace": [
            {
                "step": s.step,
                "t_ms": s.elapsed_ms,
                "total_tokens": s.total_tokens,
                "active_tree": s.active_tree,
                "tree_size": s.tree_size,
                "tree_depth": s.tree_depth,
                "accepted": s.accepted,
                "ewma_p0": s.ewma_p0,
                "text": tokenizer.decode(s.new_token_ids),
            }
            for s in adap_demo.trace
        ],
    }

    Path("results/suite_20prompt.json").write_text(
        json.dumps({"summary": summary, "per_regime": per_regime}, indent=2), encoding="utf-8"
    )
    Path("results/demo_trace.json").write_text(json.dumps(demo_payload, indent=2), encoding="utf-8")

    print("\n================ OVERALL 20-PROMPT SUMMARY ================", flush=True)
    for m in all_methods:
        s = summary["overall"][m]
        print(
            f"  {m:18s}: {s['mean_tps']:6.1f} tok/s  95% CI [{s['ci95'][0]:5.1f}, {s['ci95'][1]:5.1f}]  acc={s['mean_acc']:.2f}",
            flush=True,
        )
    print(
        f"\n[demo] 140-tok Mixed trace: Eager={demo_payload['eager_tps']:.1f} tok/s "
        f"vs Adaptive={demo_payload['adaptive_tps']:.1f} tok/s ({demo_payload['adaptive_switches']} tree switches)",
        flush=True,
    )

    del target_runner, draft_runner, target, draft
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
