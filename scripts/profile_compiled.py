"""Quick benchmark comparing Eager vs native PyTorch CUDAGraph (StaticCache) latency.

Uses pure torch.cuda.CUDAGraph() — zero C compiler, zero Triton, instant capture!
"""

from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, StaticCache


@torch.no_grad()
def bench_cudagraph(
    model_id: str,
    ks: tuple[int, ...],
    max_cache_len: int = 512,
    prefix_len: int = 128,
    warmup: int = 5,
    iters: int = 40,
) -> dict[str, float]:
    device = torch.device("cuda")
    dtype = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device).eval()

    results: dict[str, float] = {}
    cache = StaticCache(config=model.config, max_cache_len=max_cache_len)
    pref = torch.randint(10, 5000, (1, prefix_len), device=device)
    pref_pos = torch.arange(prefix_len, device=device)
    _ = model(input_ids=pref, cache_position=pref_pos, past_key_values=cache, use_cache=True)
    torch.cuda.synchronize()

    pool = torch.cuda.graphs.graph_pool_handle()
    captured_graphs: list[Any] = []
    static_buffers: list[Any] = []

    for k in ks:
        # Static input buffers for CUDA Graph replay (kept alive for pool lifetime)
        q_ids = torch.randint(10, 5000, (1, k), device=device)
        pos_ids = torch.arange(prefix_len, prefix_len + k, device=device).unsqueeze(0)
        cache_pos = torch.arange(prefix_len, prefix_len + k, device=device, dtype=torch.long)
        attn_mask = torch.zeros((1, 1, k, max_cache_len), device=device, dtype=dtype)
        attn_mask[:, :, :, prefix_len + k :] = torch.finfo(dtype).min
        static_buffers.append((q_ids, pos_ids, cache_pos, attn_mask))
        torch.cuda.synchronize()

        # Warmup on a side stream before capturing CUDA Graph
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                _ = model(
                    input_ids=q_ids,
                    attention_mask=attn_mask,
                    position_ids=pos_ids,
                    cache_position=cache_pos,
                    past_key_values=cache,
                    use_cache=True,
                )
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=pool):
            static_logits = model(
                input_ids=q_ids,
                attention_mask=attn_mask,
                position_ids=pos_ids,
                cache_position=cache_pos,
                past_key_values=cache,
                use_cache=True,
            ).logits
        captured_graphs.append((g, static_logits))

        times: list[float] = []
        for step in range(warmup + iters):
            for layer in cache.layers:
                layer.cumulative_length.fill_(prefix_len)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            start.record()
            g.replay()
            end.record()
            torch.cuda.synchronize()
            if step >= warmup:
                times.append(float(start.elapsed_time(end)))

        med = float(np.median(times))
        results[str(k)] = round(med, 4)
        print(f"  [cudagraph] {model_id.split('/')[-1]:13s} k={k:2d}: {med:6.3f} ms", flush=True)

    captured_graphs.clear()
    static_buffers.clear()
    del cache, model
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    return results


def main() -> None:
    print("[profile_compiled] Benchmarking native torch.cuda.CUDAGraph + StaticCache...", flush=True)
    draft_res = bench_cudagraph("HuggingFaceTB/SmolLM2-135M", ks=(1, 4, 8))
    target_res = bench_cudagraph("HuggingFaceTB/SmolLM2-1.7B", ks=(1, 8, 16, 32, 64))

    out = {"draft_cudagraph_ms": draft_res, "target_cudagraph_ms": target_res}
    out_path = Path("results/gpu_profile_cudagraph.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[profile_compiled] Saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
