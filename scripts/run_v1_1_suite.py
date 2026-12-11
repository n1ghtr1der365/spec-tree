"""SpecTree v1.1 Upgrade Suite:
  1. 4-Tier Adaptive SpecTree (ultra=Linear d=6, deep, balanced, wide) on 20 SmolLM2 prompts.
  2. Live GPU Stochastic Rejection Sampling (T=0.7) benchmark on SmolLM2.
  3. Cross-Architecture Generalization on Qwen2.5-0.5B -> Qwen2.5-1.5B (8 prompts, 4 regimes).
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

from scripts.run_full_suite import PROMPT_SUITE, bootstrap_ci, make_latency_interpolator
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


def run_smollm2_v1_1() -> dict[str, Any]:
    cg_profile = json.loads(Path("results/gpu_profile_cudagraph.json").read_text(encoding="utf-8"))
    accept_rates = json.loads(Path("results/acceptance_rates.json").read_text(encoding="utf-8"))
    target_lat = make_latency_interpolator(cg_profile["target_cudagraph_ms"])
    draft_ms = float(cg_profile["draft_cudagraph_ms"]["4"])

    device = torch.device("cuda")
    dtype = torch.bfloat16
    target_id = "HuggingFaceTB/SmolLM2-1.7B"
    draft_id = "HuggingFaceTB/SmolLM2-135M"

    print(f"[v1.1] Loading {target_id} + {draft_id}...", flush=True)
    tok = AutoTokenizer.from_pretrained(target_id)
    target = AutoModelForCausalLM.from_pretrained(target_id, dtype=dtype).to(device).eval()
    draft = AutoModelForCausalLM.from_pretrained(draft_id, dtype=dtype).to(device).eval()

    tr = CUDAGraphRunner(target, max_cache_len=512)
    dr = CUDAGraphRunner(draft, max_cache_len=512)

    _, tree_deep = optimize_tree_hardware_dp(np.array(accept_rates["code"]), target_lat, draft_ms, max_budget=24, max_depth=6, max_branch=3)
    _, tree_bal = optimize_tree_hardware_dp(np.array(accept_rates["math"]), target_lat, draft_ms, max_budget=24, max_depth=4, max_branch=4)
    _, tree_wide = optimize_tree_hardware_dp(np.array(accept_rates["prose"]), target_lat, draft_ms, max_budget=24, max_depth=3, max_branch=4)

    portfolio = {
        "ultra": compile_tree_plan("ultra", build_linear_chain(6), device, dtype),
        "deep": compile_tree_plan("deep", tree_deep, device, dtype),
        "balanced": compile_tree_plan("balanced", tree_bal, device, dtype),
        "wide": compile_tree_plan("wide", tree_wide, device, dtype),
    }
    tr.ensure_graph(1)
    for p in portfolio.values():
        prepare_plan_graphs(tr, dr, p)

    # Warmup
    w_ids = tok(PROMPT_SUITE["code"][0], return_tensors="pt").input_ids.to(device)
    _ = generate_adaptive_spec_tree_cg(tr, dr, portfolio, w_ids, 12, controller=AdaptiveTreeController(enable_ultra=True))

    # 1. 20-prompt 4-tier Adaptive SpecTree benchmark (T=0)
    per_regime: dict[str, list[dict[str, Any]]] = {}
    for regime, prompts in PROMPT_SUITE.items():
        per_regime[regime] = []
        for idx, prompt in enumerate(prompts):
            ids = tok(prompt, return_tensors="pt").input_ids.to(device)
            res = generate_adaptive_spec_tree_cg(
                tr, dr, portfolio, ids, max_new_tokens=96,
                controller=AdaptiveTreeController(alpha=0.30, init_p0=0.78, ultra_thresh=0.88, high_thresh=0.80, low_thresh=0.70, enable_ultra=True),
            )
            time.sleep(0.015)
            per_regime[regime].append(
                {
                    "tok_per_s": round(res.stats.tokens_per_sec, 2),
                    "acc_per_step": round(res.stats.mean_accepted_per_step, 3),
                    "switches": res.tree_switches,
                }
            )
        mean_r = float(np.mean([x["tok_per_s"] for x in per_regime[regime]]))
        print(f"  [4-tier Adaptive] {regime:5s}: mean={mean_r:.2f} tok/s", flush=True)

    all_tps = [x["tok_per_s"] for reg in PROMPT_SUITE for x in per_regime[reg]]
    all_acc = [x["acc_per_step"] for reg in PROMPT_SUITE for x in per_regime[reg]]
    mean_all, lo, hi = bootstrap_ci(all_tps)
    print(f"  [4-tier Adaptive] OVERALL 20-prompt: {mean_all:.2f} tok/s  95% CI [{lo:.2f}, {hi:.2f}]  acc={np.mean(all_acc):.2f}", flush=True)

    # 2. Live GPU Stochastic Rejection Sampling (T=0.7) on 4 representative prompts
    stoch_results: dict[str, Any] = {}
    for regime in ("code", "math", "prose", "mixed"):
        ids = tok(PROMPT_SUITE[regime][0], return_tensors="pt").input_ids.to(device)
        st_cg = generate_autoregressive_cg(tr, ids, max_new_tokens=64)
        time.sleep(0.015)
        st_stoch = generate_adaptive_spec_tree_cg(
            tr, dr, portfolio, ids, max_new_tokens=64,
            controller=AdaptiveTreeController(enable_ultra=True),
            temperature=0.7, seed=42,
        )
        time.sleep(0.015)
        stoch_results[regime] = {
            "cg_ar_tps": round(st_cg.tokens_per_sec, 2),
            "stoch_adaptive_tps": round(st_stoch.stats.tokens_per_sec, 2),
            "stoch_acc": round(st_stoch.stats.mean_accepted_per_step, 3),
            "speedup_vs_cg": round(st_stoch.stats.tokens_per_sec / st_cg.tokens_per_sec, 3),
        }
        print(
            f"  [Stochastic T=0.7] {regime:5s}: CG-AR={st_cg.tokens_per_sec:.1f} vs "
            f"Stoch-Adaptive={st_stoch.stats.tokens_per_sec:.1f} tok/s (acc={st_stoch.stats.mean_accepted_per_step:.2f})",
            flush=True,
        )

    del tr, dr, target, draft
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "adaptive_4tier": {
            "per_regime": per_regime,
            "regime_means": {
                r: {
                    "mean_tps": round(float(np.mean([x["tok_per_s"] for x in per_regime[r]])), 2),
                    "mean_acc": round(float(np.mean([x["acc_per_step"] for x in per_regime[r]])), 3),
                }
                for r in PROMPT_SUITE
            },
            "overall": {
                "mean_tps": round(mean_all, 2),
                "ci95": [round(lo, 2), round(hi, 2)],
                "mean_acc": round(float(np.mean(all_acc)), 3),
            },
        },
        "stochastic_t07": stoch_results,
    }


def run_qwen25_generalization() -> dict[str, Any]:
    device = torch.device("cuda")
    dtype = torch.bfloat16
    target_id = "Qwen/Qwen2.5-1.5B"
    draft_id = "Qwen/Qwen2.5-0.5B"

    print(f"\n[v1.1] Loading cross-architecture pair: {draft_id} -> {target_id}...", flush=True)
    tok = AutoTokenizer.from_pretrained(target_id)
    target = AutoModelForCausalLM.from_pretrained(target_id, dtype=dtype).to(device).eval()
    draft = AutoModelForCausalLM.from_pretrained(draft_id, dtype=dtype).to(device).eval()

    tr = CUDAGraphRunner(target, max_cache_len=512)
    dr = CUDAGraphRunner(draft, max_cache_len=512)

    plan_lin5 = compile_tree_plan("linear_d5", build_linear_chain(5), device, dtype)
    portfolio = {
        "ultra": compile_tree_plan("ultra", build_linear_chain(6), device, dtype),
        "deep": compile_tree_plan("deep", build_balanced_tree(2, 4, max_nodes=20), device, dtype),
        "balanced": compile_tree_plan("balanced", build_balanced_tree(2, 3, max_nodes=15), device, dtype),
        "wide": compile_tree_plan("wide", build_balanced_tree(3, 2, max_nodes=13), device, dtype),
    }
    tr.ensure_graph(1)
    prepare_plan_graphs(tr, dr, plan_lin5)
    for p in portfolio.values():
        prepare_plan_graphs(tr, dr, p)

    # Warmup
    w_ids = tok(PROMPT_SUITE["code"][0], return_tensors="pt").input_ids.to(device)
    _ = generate_autoregressive(target, w_ids, 12)
    _ = generate_autoregressive_cg(tr, w_ids, 12)
    _ = generate_adaptive_spec_tree_cg(tr, dr, portfolio, w_ids, 12, controller=AdaptiveTreeController(enable_ultra=True))

    max_new = 96
    methods = ("eager_ar", "cudagraph_ar", "linear_d5", "adaptive_spectree")
    per_regime: dict[str, dict[str, list[dict[str, Any]]]] = {}

    for regime in ("code", "math", "prose", "mixed"):
        per_regime[regime] = {m: [] for m in methods}
        for prompt in PROMPT_SUITE[regime][:2]:  # 2 prompts per regime = 8 prompts total
            ids = tok(prompt, return_tensors="pt").input_ids.to(device)
            st_e = generate_autoregressive(target, ids, max_new)
            time.sleep(0.015)
            st_cg = generate_autoregressive_cg(tr, ids, max_new)
            time.sleep(0.015)
            st_lin = generate_spec_tree_cg(tr, dr, plan_lin5.tree, ids, max_new, plan=plan_lin5)
            time.sleep(0.015)
            st_ad = generate_adaptive_spec_tree_cg(
                tr, dr, portfolio, ids, max_new,
                controller=AdaptiveTreeController(alpha=0.30, init_p0=0.78, ultra_thresh=0.88, high_thresh=0.80, low_thresh=0.70, enable_ultra=True),
            )
            time.sleep(0.015)

            for m, st in (("eager_ar", st_e), ("cudagraph_ar", st_cg), ("linear_d5", st_lin), ("adaptive_spectree", st_ad.stats)):
                per_regime[regime][m].append(
                    {"tok_per_s": round(st.tokens_per_sec, 2), "acc_per_step": round(st.mean_accepted_per_step, 3)}
                )

        print(
            f"  [Qwen2.5] {regime:5s}: Eager={np.mean([x['tok_per_s'] for x in per_regime[regime]['eager_ar']]):5.1f} | "
            f"CG-AR={np.mean([x['tok_per_s'] for x in per_regime[regime]['cudagraph_ar']]):5.1f} | "
            f"Lin5={np.mean([x['tok_per_s'] for x in per_regime[regime]['linear_d5']]):5.1f} | "
            f"Adap={np.mean([x['tok_per_s'] for x in per_regime[regime]['adaptive_spectree']]):5.1f}",
            flush=True,
        )

    overall: dict[str, Any] = {}
    for m in methods:
        tps_all = [x["tok_per_s"] for r in per_regime for x in per_regime[r][m]]
        acc_all = [x["acc_per_step"] for r in per_regime for x in per_regime[r][m]]
        mean_tps, lo, hi = bootstrap_ci(tps_all)
        overall[m] = {"mean_tps": round(mean_tps, 2), "ci95": [round(lo, 2), round(hi, 2)], "mean_acc": round(float(np.mean(acc_all)), 3)}
        print(f"  [Qwen2.5 OVERALL] {m:18s}: {mean_tps:5.1f} tok/s  95% CI [{lo:5.1f}, {hi:5.1f}]  acc={np.mean(acc_all):.2f}", flush=True)

    peak_vram = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
    del tr, dr, target, draft
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "target_model": target_id,
        "draft_model": draft_id,
        "peak_vram_gb": peak_vram,
        "per_regime": per_regime,
        "overall": overall,
    }


def main() -> None:
    smol = run_smollm2_v1_1()
    qwen = run_qwen25_generalization()
    out = {"smollm2": smol, "qwen25": qwen}
    out_path = Path("results/v1_1_upgrades.json")
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[v1.1] Saved all results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
