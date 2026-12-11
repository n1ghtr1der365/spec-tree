"""RTX 4060 Verification Latency Profiler T(k) & Draft Step Profiler.

Run ONLY when the GPU is idle:
    uv run python -m src.profiler --device cuda --out results/gpu_profile.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def profile_model_latency(
    target_model_id: str = "HuggingFaceTB/SmolLM2-1.7B",
    draft_model_id: str = "HuggingFaceTB/SmolLM2-135M",
    device: str = "cuda",
    prefix_len: int = 256,
    ks: tuple[int, ...] = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64),
    warmup: int = 10,
    iters: int = 40,
) -> dict[str, Any]:
    import gc
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM

    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    if device == "cpu":
        dtype = torch.float32

    print(f"[profiler] Loading target={target_model_id} ({dtype}) on {device}...", flush=True)
    target = AutoModelForCausalLM.from_pretrained(target_model_id, dtype=dtype).to(device).eval()

    print(f"[profiler] Loading draft={draft_model_id} ({dtype}) on {device}...", flush=True)
    draft = AutoModelForCausalLM.from_pretrained(draft_model_id, dtype=dtype).to(device).eval()

    vocab_size = int(target.config.vocab_size)
    prefix_ids = torch.randint(10, min(vocab_size, 10000), (1, prefix_len), device=device)

    def _time_forward(model: Any, k: int) -> float:
        with torch.no_grad():
            base_out = model(prefix_ids, use_cache=True)
            base_kv = base_out.past_key_values
            cand_ids = torch.randint(10, min(vocab_size, 10000), (1, k), device=device)
            pos_ids = torch.arange(prefix_len, prefix_len + k, device=device).unsqueeze(0)

            times_ms: list[float] = []
            for step in range(warmup + iters):
                excess = base_kv.get_seq_length() - prefix_len
                if excess > 0:
                    base_kv.crop(-excess)

                if device == "cuda":
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    torch.cuda.synchronize()
                    start.record()
                    _ = model(cand_ids, position_ids=pos_ids, past_key_values=base_kv, use_cache=True)
                    end.record()
                    torch.cuda.synchronize()
                    elapsed = float(start.elapsed_time(end))
                else:
                    import time
                    t0 = time.perf_counter()
                    _ = model(cand_ids, position_ids=pos_ids, past_key_values=base_kv, use_cache=True)
                    elapsed = (time.perf_counter() - t0) * 1000.0

                if step >= warmup:
                    times_ms.append(elapsed)

        return float(np.median(times_ms))

    target_curve: dict[str, float] = {}
    for k in ks:
        ms = _time_forward(target, k)
        target_curve[str(k)] = round(ms, 4)
        print(f"  target k={k:2d}: {ms:7.3f} ms  ({ms / target_curve['1']:.2f}x of k=1)", flush=True)

    draft_k1_ms = _time_forward(draft, 1)
    print(f"  draft  k= 1: {draft_k1_ms:7.3f} ms", flush=True)

    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    vram_gb = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 3) if device == "cuda" else 0.0
    )

    del target, draft, prefix_ids
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    return {
        "device": gpu_name,
        "dtype": str(dtype),
        "target_model": target_model_id,
        "draft_model": draft_model_id,
        "prefix_len": prefix_len,
        "peak_vram_gb": vram_gb,
        "draft_step_ms": round(draft_k1_ms, 4),
        "target_latency_ms": target_curve,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile GPU verification latency T(k)")
    parser.add_argument("--target", default="HuggingFaceTB/SmolLM2-1.7B")
    parser.add_argument("--draft", default="HuggingFaceTB/SmolLM2-135M")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--prefix-len", type=int, default=256)
    parser.add_argument("--out", default="results/gpu_profile.json")
    args = parser.parse_args()

    profile = profile_model_latency(
        target_model_id=args.target,
        draft_model_id=args.draft,
        device=args.device,
        prefix_len=args.prefix_len,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    print(f"[profiler] Saved profile to {out_path} (peak VRAM: {profile['peak_vram_gb']} GB)")


if __name__ == "__main__":
    main()
