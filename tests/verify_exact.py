"""Standalone 100% Lossless Exactness Gate for SpecTree on real SmolLM2 models.

Asserts exact token-for-token equivalence between:
  - Standard Autoregressive decoding
  - Linear Speculative Chain (depth=4)
  - Fixed Balanced Tree (2x3)
  - Hardware-Optimal DP Tree
across Code, Math, and Prose prompts, and logs empirical acceptance rates.

Run when GPU is idle:
    python -m tests.verify_exact
"""

from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.tree_decoder import (
    generate_autoregressive,
    generate_spec_tree,
    profile_acceptance_rates,
)
from src.tree_optimizer import (
    build_balanced_tree,
    build_linear_chain,
    solve_tree_heap_fixed,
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


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    target_id = "HuggingFaceTB/SmolLM2-1.7B"
    draft_id = "HuggingFaceTB/SmolLM2-135M"

    print(f"[verify] Loading {target_id} + {draft_id} ({dtype}) on {device}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(target_id)
    target = AutoModelForCausalLM.from_pretrained(target_id, dtype=dtype).to(device).eval()
    draft = AutoModelForCausalLM.from_pretrained(draft_id, dtype=dtype).to(device).eval()

    # 1. Measure real empirical acceptance probabilities p(r) per domain
    domain_probs: dict[str, list[float]] = {}
    for domain, prompt in PROMPTS.items():
        probs = profile_acceptance_rates(target, draft, tokenizer, [prompt], max_new_tokens=64, top_k=6)
        domain_probs[domain] = [round(float(x), 4) for x in probs]
        print(f"  [accept] {domain:5s}: p(r)={domain_probs[domain]}  (top-1={probs[0]:.3f}, top-6 sum={probs.sum():.3f})", flush=True)

    # 2. Exactness gate across 3 distinct tree topologies on all 3 domains
    avg_probs = np.mean(list(domain_probs.values()), axis=0)
    _, dp_tree = solve_tree_heap_fixed(avg_probs, budget=24, max_depth=5)
    trees = {
        "linear_d4": build_linear_chain(4),
        "balanced_2x3": build_balanced_tree(branch_factor=2, depth=3),
        "dp_n24_d5": dp_tree,
    }

    max_new = 48
    all_passed = True
    for domain, prompt in PROMPTS.items():
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
        ar = generate_autoregressive(target, input_ids, max_new_tokens=max_new)
        print(f"\n[domain={domain}] AR: {ar.tokens_per_sec:.1f} tok/s ({ar.new_tokens} tok)", flush=True)

        for name, tree in trees.items():
            sp = generate_spec_tree(target, draft, tree, input_ids, max_new_tokens=max_new)
            exact = sp.tokens == ar.tokens
            status = "EXACT_MATCH" if exact else "MISMATCH"
            if not exact:
                all_passed = False
                # Report first differing position for debugging
                for idx, (a, b) in enumerate(zip(ar.tokens, sp.tokens)):
                    if a != b:
                        print(f"  FAIL {name}: first diff at pos {idx} (ar={a}, spec={b})", flush=True)
                        break
            print(
                f"  {name:14s} [{status}] | acc/step={sp.mean_accepted_per_step:.2f} "
                f"| tgt_steps={sp.target_steps:2d} | {sp.tokens_per_sec:.1f} tok/s",
                flush=True,
            )

    # Save empirical acceptance rates for Phase 3 benchmarks
    out_path = Path("results/acceptance_rates.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(domain_probs, indent=2), encoding="utf-8")

    # Clean release of GPU memory
    del target, draft
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    if not all_passed:
        raise SystemExit("EXACTNESS GATE FAILED")
    print("\n[verify] ALL 9/9 TREE VERIFICATION CHECKS PASSED 100% TOKEN-FOR-TOKEN!", flush=True)


if __name__ == "__main__":
    main()
