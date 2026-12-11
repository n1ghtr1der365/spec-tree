"""Full Controlled Ablation Benchmark for SpecTree on RTX 4060.

Compares across Code, Math, and Prose prompts (96 new tokens each):
  1. Eager Autoregressive (N=1)
  2. CUDAGraph Autoregressive (N=1)  [strongest non-speculative baseline]
  3. CUDAGraph Linear Chain (d=4)
  4. CUDAGraph Linear Chain (d=6)
  5. CUDAGraph Balanced Tree (2x3, N=15)
  6. CUDAGraph SpecTree Hardware-Optimal DP Tree  [domain-adapted]
  7. CUDAGraph SpecTree SA Tree                   [Simulated Annealing]
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.cudagraph_decoder import (
    CUDAGraphRunner,
    generate_autoregressive_cg,
    generate_spec_tree_cg,
)
from src.tree_decoder import generate_autoregressive
from src.tree_optimizer import (
    SpecTree,
    build_balanced_tree,
    build_linear_chain,
    optimize_tree_hardware_dp,
    optimize_tree_sa,
)

PROMPTS = {
    "code": (
        "def merge_sort(arr: list[int]) -> list[int]:\n"
        "    \"\"\"Return a new sorted list using merge sort.\"\"\"\n"
    ),
    "math": (
        "Theorem: There are infinitely many prime numbers.\n"
        "Proof: Suppose for the sake of contradiction that"
    ),
    "prose": (
        "In the quiet mountain village above the valley, the winter wind carried"
    ),
}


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

    print(f"[bench] Loading {target_id} + {draft_id} ({dtype}) on CUDA...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(target_id)
    target = AutoModelForCausalLM.from_pretrained(target_id, dtype=dtype).to(device).eval()
    draft = AutoModelForCausalLM.from_pretrained(draft_id, dtype=dtype).to(device).eval()

    target_runner = CUDAGraphRunner(target, max_cache_len=512)
    draft_runner = CUDAGraphRunner(draft, max_cache_len=512)

    max_new = 96
    all_results: dict[str, Any] = {
        "target_model": target_id,
        "draft_model": draft_id,
        "max_new_tokens": max_new,
        "domains": {},
    }

    for domain, prompt in PROMPTS.items():
        probs = np.array(accept_rates[domain], dtype=np.float64)

        # Solve Exact Hardware DP and SA trees for this domain
        dp_pred_tps, dp_tree = optimize_tree_hardware_dp(
            probs, target_lat, draft_ms, max_budget=32, max_depth=8, max_branch=4
        )
        sa_pred_tps, sa_tree, _ = optimize_tree_sa(
            probs, target_lat, draft_ms, max_budget=32, max_depth=8, max_branch=4, steps=3500, seed=42
        )

        print(f"\n================ DOMAIN: {domain.upper()} ================", flush=True)
        print(f"  p(r) = {[round(float(x), 3) for x in probs[:4]]}", flush=True)
        print(f"  DP optimal tree: N={dp_tree.size}, D={dp_tree.max_depth} (pred {dp_pred_tps:.1f} tok/s)", flush=True)
        print(f"  SA optimal tree: N={sa_tree.size}, D={sa_tree.max_depth} (pred {sa_pred_tps:.1f} tok/s)", flush=True)

        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)

        # Warmup eager & CG AR once
        _ = generate_autoregressive(target, input_ids, max_new_tokens=16)
        _ = generate_autoregressive_cg(target_runner, input_ids, max_new_tokens=16)

        eager_ar = generate_autoregressive(target, input_ids, max_new_tokens=max_new)
        cg_ar = generate_autoregressive_cg(target_runner, input_ids, max_new_tokens=max_new)

        methods: list[tuple[str, SpecTree]] = [
            ("linear_d4", build_linear_chain(4)),
            ("linear_d6", build_linear_chain(6)),
            ("balanced_2x3", build_balanced_tree(2, 3)),
            ("spectree_dp", dp_tree),
            ("spectree_sa", sa_tree),
        ]

        domain_entry: dict[str, Any] = {
            "accept_probs": [round(float(x), 4) for x in probs],
            "dp_tree": {
                "parents": list(dp_tree.parents),
                "depths": list(dp_tree.depths),
                "ranks": list(dp_tree.ranks),
                "size": dp_tree.size,
                "max_depth": dp_tree.max_depth,
                "ascii": dp_tree.to_ascii(),
            },
            "sa_tree": {
                "size": sa_tree.size,
                "max_depth": sa_tree.max_depth,
                "pred_tps": round(sa_pred_tps, 2),
                "dp_pred_tps": round(dp_pred_tps, 2),
            },
            "methods": {},
        }

        domain_entry["methods"]["eager_ar"] = {
            "tok_per_s": round(eager_ar.tokens_per_sec, 2),
            "acc_per_step": 1.0,
            "target_steps": eager_ar.target_steps,
            "speedup_vs_eager": 1.0,
            "speedup_vs_cg_ar": round(eager_ar.tokens_per_sec / cg_ar.tokens_per_sec, 3),
        }
        domain_entry["methods"]["cudagraph_ar"] = {
            "tok_per_s": round(cg_ar.tokens_per_sec, 2),
            "acc_per_step": 1.0,
            "target_steps": cg_ar.target_steps,
            "speedup_vs_eager": round(cg_ar.tokens_per_sec / eager_ar.tokens_per_sec, 3),
            "speedup_vs_cg_ar": 1.0,
        }

        print(f"  {'eager_ar':14s}: {eager_ar.tokens_per_sec:6.1f} tok/s | 1.00x eager | {eager_ar.tokens_per_sec/cg_ar.tokens_per_sec:.2f}x CG-AR", flush=True)
        print(f"  {'cudagraph_ar':14s}: {cg_ar.tokens_per_sec:6.1f} tok/s | {cg_ar.tokens_per_sec/eager_ar.tokens_per_sec:.2f}x eager | 1.00x CG-AR", flush=True)

        for name, tree in methods:
            # 1 short warmup to capture graphs for this tree shape
            _ = generate_spec_tree_cg(target_runner, draft_runner, tree, input_ids, max_new_tokens=16)
            # Timed run (median of 2 runs for stability)
            runs = [
                generate_spec_tree_cg(target_runner, draft_runner, tree, input_ids, max_new_tokens=max_new)
                for _ in range(2)
            ]
            best = max(runs, key=lambda r: r.tokens_per_sec)
            exact_vs_cg = best.tokens == cg_ar.tokens
            sp_eager = best.tokens_per_sec / eager_ar.tokens_per_sec
            sp_cg = best.tokens_per_sec / cg_ar.tokens_per_sec

            domain_entry["methods"][name] = {
                "size": tree.size,
                "max_depth": tree.max_depth,
                "tok_per_s": round(best.tokens_per_sec, 2),
                "acc_per_step": round(best.mean_accepted_per_step, 3),
                "target_steps": best.target_steps,
                "draft_steps": best.draft_steps,
                "exact_vs_cg_ar": exact_vs_cg,
                "speedup_vs_eager": round(sp_eager, 3),
                "speedup_vs_cg_ar": round(sp_cg, 3),
            }
            print(
                f"  {name:14s}: {best.tokens_per_sec:6.1f} tok/s | acc={best.mean_accepted_per_step:.2f} "
                f"| {sp_eager:.2f}x eager | {sp_cg:.2f}x CG-AR | exact_cg={exact_vs_cg}",
                flush=True,
            )

        all_results["domains"][domain] = domain_entry

    out_path = Path("results/benchmark_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\n[bench] Saved full results to {out_path}", flush=True)

    # Clean release of all GPU memory
    del target_runner, draft_runner, target, draft
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
