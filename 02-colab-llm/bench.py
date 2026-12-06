#!/usr/bin/env python3
"""Reproducible open-source LLM inference benchmark on a single GPU (NVIDIA L4 24GB).

Measures per model (isolated subprocess per model for clean VRAM/CUDA state):
  - HF cache download time (separate from GPU load time)
  - Engine load time (from local cache -> GPU ready)
  - Model weights VRAM (GiB) & total allocated VRAM incl. KV cache (GiB)
  - Single-request generation speed (tok/s), ~500 input tokens, 256 output tokens, 3x median
  - Concurrent 8-request total output throughput (tok/s), 3x median
  - Optional BF16 vs 4-bit AWQ comparison on the same model (Qwen3-8B) + 14B AWQ

Supports vLLM (primary) with automatic transformers fallback if vLLM is unavailable.
"""

import argparse
import gc
import inspect
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

MODELS = [
    {
        "id": "Qwen/Qwen3.5-9B",
        "label": "Qwen3.5-9B (BF16)",
        "family": "Qwen3.5",
        "params_b": 9.65,
        "precision": "BF16",
        "dtype": "bfloat16",
        "is_mm": True,
        "release": "2026-02",
        "arch_note": "混合线性注意力 (Gated DeltaNet + GQA)",
        "extra_llm_kwargs": {"max_num_seqs": 64},
    },
    {
        "id": "google/gemma-4-E4B-it",
        "label": "Gemma-4-E4B-it (BF16)",
        "family": "Gemma 4",
        "params_b": 8.00,
        "precision": "BF16",
        "dtype": "bfloat16",
        "is_mm": True,
        "release": "2026-03",
        "arch_note": "8.0B总参 / 4.5B有效参数 (PLE)",
    },
    {
        "id": "Qwen/Qwen3-8B",
        "label": "Qwen3-8B (BF16)",
        "family": "Qwen3",
        "params_b": 8.19,
        "precision": "BF16",
        "dtype": "bfloat16",
        "is_mm": False,
        "release": "2025-04",
        "arch_note": "标准稠密 GQA Transformer",
    },
    {
        "id": "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
        "label": "DeepSeek-R1-Llama-8B (BF16)",
        "family": "DeepSeek / Llama",
        "params_b": 8.03,
        "precision": "BF16",
        "dtype": "bfloat16",
        "is_mm": False,
        "release": "2025-01",
        "arch_note": "Llama-3.1 8B 架构推理蒸馏",
    },
    {
        "id": "Qwen/Qwen3-8B-AWQ",
        "label": "Qwen3-8B (AWQ 4-bit)",
        "family": "Qwen3",
        "params_b": 8.19,
        "precision": "AWQ 4-bit",
        "dtype": "auto",
        "is_mm": False,
        "release": "2025-05",
        "arch_note": "4-bit AWQ 量化对比",
    },
    {
        "id": "Qwen/Qwen3-14B-AWQ",
        "label": "Qwen3-14B (AWQ 4-bit)",
        "family": "Qwen3",
        "params_b": 14.77,
        "precision": "AWQ 4-bit",
        "dtype": "auto",
        "is_mm": False,
        "release": "2025-05",
        "arch_note": "14B 4-bit AWQ 量化部署",
    },
]

BENCH_CONFIG = {
    "target_input_tokens": 500,
    "output_tokens": 256,
    "single_repeats": 3,
    "concurrent_batch_size": 8,
    "concurrent_repeats": 3,
    "gpu_memory_utilization": 0.90,
    "max_model_len": 2048,
    "enable_prefix_caching": False,
    "ignore_eos": True,
    "temperature": 0.0,
}

BASE_PASSAGE = (
    "在单卡 24GB 显存的 GPU（例如 NVIDIA L4）上部署开源大语言模型时，推理吞吐与延迟主要受限于两个核心瓶颈："
    "第一阶段 Prefill（预填充）通常是计算密集型（Compute-bound），其耗时取决于提示词长度与矩阵乘算力；"
    "第二阶段 Decode（自回归解码）在低并发时属于显存带宽密集型（Memory-bandwidth-bound），每生成一个 token "
    "都需要将全部模型权重以及当前请求的 KV Cache 从高带宽显存读取到计算核心中。"
    "NVIDIA L4 基于 Ada Lovelace 架构，配备 24GB GDDR6 显存，理论显存带宽约 300 GB/s，显著低于 A100 或 H100 的 HBM 带宽，"
    "因此模型参数体积、权重精度（BF16 vs FP8 vs 4-bit AWQ）以及注意力机制的 KV Cache 占用，对实际 tokens/s 影响极为显著。"
    "在工程实践中，PagedAttention 和连续批处理（Continuous Batching）能够将多个并发请求打包成更大的矩阵乘法，"
    "把解码阶段从纯带宽受限逐步推向算力利用率更高的区间，从而在并发数为 8 或 16 时实现数倍的总吞吐提升。"
    "此外，近年来新一代小尺寸模型在架构上出现了明显分化：一类继续沿用经典的分组查询注意力（GQA）稠密结构，生态兼容性最好；"
    "另一类引入线性注意力与传统注意力混合的 Hybrid 架构（如 Gated DeltaNet），在长上下文和高并发下能够大幅压缩 KV Cache 增长；"
    "还有一类采用逐层嵌入（Per-Layer Embeddings, PLE）等参数效率设计，在总参数量维持 8B 级别的同时降低每步激活计算量。"
    "与此同时，4-bit AWQ 结合 Marlin 融合算子可以在几乎不牺牲核心任务质量的前提下，将 8B 模型的权重显存从约 16GB 压缩到 6GB 左右，"
    "甚至让 14B 级别的模型也能轻松塞进单张 24GB 显存卡，并留出充足的显存给高并发 KV Cache 池。"
    "为了公平对比不同架构与量化策略在真实业务场景下的表现，基准测试需要严格控制输入长度与输出长度，隔离网络下载与本地权重加载时间，"
    "禁用前缀缓存以避免并发测试出现虚高的吞吐数字，并在每次测试前完成 CUDA Graph 预热。"
    "请基于以上技术背景，系统分析在单卡 24GB 显存服务器上选型 7B 至 14B 开源模型时，应当如何权衡单请求响应速度、"
    "多路并发总吞吐、模型冷启动加载耗时与显存安全余量，并给出面向不同业务负载（如实时对话助手、离线批量抽取、代码补全服务）的具体架构建议与量化选型清单。"
    "请分点展开论述，涵盖显存带宽 roofline 分析、KV Cache 容量估算、量化精度折中以及生产监控指标设计。"
    "When deploying open-weight LLMs on a single 24GB GPU such as the NVIDIA L4, memory bandwidth (~300 GB/s) "
    "becomes the primary bottleneck during single-stream autoregressive decoding, whereas batched decoding across "
    "8 concurrent requests amortizes weight reads and substantially boosts aggregate throughput. "
    "Comparing BF16 dense transformers, hybrid linear-attention architectures, per-layer-embedding models, and "
    "4-bit AWQ quantized checkpoints under identical prompt and decode lengths reveals practical trade-offs for "
    "real-world serving workloads."
)

SCENARIO_PREFIXES = [
    "场景一（在线客服对话系统，要求低首字延迟与稳定并发）：",
    "场景二（自动化代码审查与补全服务，中等上下文与高吞吐）：",
    "场景三（跨境电商多语言商品描述批量生成任务，8路并行）：",
    "场景四（金融研报结构化信息抽取流水线，强调显存安全边界）：",
    "场景五（企业内部知识库 RAG 问答引擎，高频短文生成）：",
    "场景六（开发者本地工作站与云端按量 GPU 混合部署方案）：",
    "场景七（边缘推理节点冷启动与多模型快速切换调度策略）：",
    "场景八（科研实验与评测脚本的批量推理吞吐优化实践）：",
]


def query_nvidia_smi():
    """Return GPU name, driver, total MiB, used MiB via nvidia-smi."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        ).strip()
        line = out.splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        return {
            "gpu_name": parts[0],
            "driver_version": parts[1],
            "memory_total_mib": int(float(parts[2])),
            "memory_used_mib": int(float(parts[3])),
        }
    except Exception:
        return {}


def collect_environment(backend: str):
    import torch
    import transformers

    smi = query_nvidia_smi()
    vllm_ver = None
    try:
        import vllm

        vllm_ver = getattr(vllm, "__version__", "installed")
    except Exception:
        vllm_ver = None

    ram_gib = None
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    ram_gib = round(int(line.split()[1]) / (1024 * 1024), 1)
                    break
    except Exception:
        pass

    return {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "backend": backend,
        "gpu_name": smi.get("gpu_name") or (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "unknown"),
        "gpu_vram_total_mib": smi.get("memory_total_mib"),
        "gpu_vram_total_gib": round(smi["memory_total_mib"] / 1024.0, 2) if smi.get("memory_total_mib") else None,
        "driver_version": smi.get("driver_version"),
        "cuda_version": torch.version.cuda,
        "cpu_count": os.cpu_count(),
        "ram_total_gib": ram_gib,
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "vllm_version": vllm_ver,
        "transformers_version": transformers.__version__,
    }


def build_exact_prompts(tokenizer, target_tokens: int, count: int):
    """Build `count` distinct natural-language prompts each ~target_tokens long for this tokenizer."""
    prompts = []
    actual_lens = []
    base_repeat = (BASE_PASSAGE + "\n") * 3
    for i in range(count):
        prefix = SCENARIO_PREFIXES[i % len(SCENARIO_PREFIXES)]
        full_text = prefix + base_repeat
        ids = tokenizer.encode(full_text, add_special_tokens=False)
        # Leave room for special tokens (usually 1-2 tokens)
        sliced = ids[:target_tokens]
        text = tokenizer.decode(sliced, skip_special_tokens=True)
        # Re-encode to verify exact length
        re_ids = tokenizer.encode(text, add_special_tokens=True)
        # Trim slightly if re-encoding grew
        while len(re_ids) > target_tokens + 2 and len(sliced) > 10:
            sliced = sliced[:-1]
            text = tokenizer.decode(sliced, skip_special_tokens=True)
            re_ids = tokenizer.encode(text, add_special_tokens=True)
        prompts.append(text)
        actual_lens.append(len(re_ids))
    return prompts, actual_lens


def run_worker_vllm(model_cfg: dict, result_file: Path):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    repo_id = model_cfg["id"]
    print(f"\n[WORKER] Starting vLLM benchmark for {repo_id}", flush=True)

    # 1. Pre-download weights to local cache (timed separately from GPU load)
    t_dl0 = time.perf_counter()
    local_dir = snapshot_download(repo_id=repo_id)
    download_time_s = round(time.perf_counter() - t_dl0, 2)
    print(f"[WORKER] Downloaded/verified {repo_id} in {download_time_s}s", flush=True)

    # 2. Build ~500-token prompts using the model's own tokenizer
    tokenizer = AutoTokenizer.from_pretrained(local_dir, trust_remote_code=True)
    prompts, prompt_lens = build_exact_prompts(
        tokenizer,
        BENCH_CONFIG["target_input_tokens"],
        BENCH_CONFIG["concurrent_batch_size"],
    )
    print(f"[WORKER] Built {len(prompts)} prompts, token lens={prompt_lens}", flush=True)

    # 3. Build LLM kwargs safely for this vLLM version
    from vllm.engine.arg_utils import EngineArgs

    engine_fields = set(getattr(EngineArgs, "__dataclass_fields__", {}).keys())
    llm_sig = inspect.signature(LLM.__init__)
    supported_params = set(llm_sig.parameters.keys()) | engine_fields

    llm_kwargs = {
        "model": local_dir,
        "dtype": model_cfg["dtype"],
        "gpu_memory_utilization": BENCH_CONFIG["gpu_memory_utilization"],
        "max_model_len": BENCH_CONFIG["max_model_len"],
        "enable_prefix_caching": BENCH_CONFIG["enable_prefix_caching"],
        "trust_remote_code": True,
    }
    if model_cfg.get("is_mm"):
        # Disable multimodal vision/audio encoder for pure text benchmarking so multimodal profiling doesn't waste VRAM
        if "language_model_only" in supported_params:
            llm_kwargs["language_model_only"] = True
        elif "limit_mm_per_prompt" in supported_params:
            llm_kwargs["limit_mm_per_prompt"] = {"image": 0, "video": 0, "audio": 0}

    if model_cfg.get("extra_llm_kwargs"):
        llm_kwargs.update(model_cfg["extra_llm_kwargs"])

    # Filter to kwargs accepted by LLM.__init__ or EngineArgs
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in llm_sig.parameters.values())
    if not has_var_kw:
        llm_kwargs = {k: v for k, v in llm_kwargs.items() if k in llm_sig.parameters}

    print(f"[WORKER] Initializing vLLM LLM with kwargs={ {k: v for k, v in llm_kwargs.items() if k != 'model'} }", flush=True)

    smi_before = query_nvidia_smi()
    t_load0 = time.perf_counter()
    llm = LLM(**llm_kwargs)
    load_time_s = round(time.perf_counter() - t_load0, 2)
    smi_after_load = query_nvidia_smi()
    print(f"[WORKER] vLLM engine ready in {load_time_s}s | GPU used={smi_after_load.get('memory_used_mib')} MiB", flush=True)

    # 4. Warmup
    warmup_sp = SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True)
    _ = llm.generate([prompts[0]], warmup_sp, use_tqdm=False)
    torch.cuda.synchronize() if torch.cuda.is_available() else None

    # 5. Single-request benchmark (repeat 3x)
    sp = SamplingParams(
        temperature=BENCH_CONFIG["temperature"],
        max_tokens=BENCH_CONFIG["output_tokens"],
        min_tokens=BENCH_CONFIG["output_tokens"],
        ignore_eos=BENCH_CONFIG["ignore_eos"],
    )

    single_runs = []
    for r in range(BENCH_CONFIG["single_repeats"]):
        t0 = time.perf_counter()
        outputs = llm.generate([prompts[0]], sp, use_tqdm=False)
        elapsed = time.perf_counter() - t0
        out0 = outputs[0]
        in_tok = len(out0.prompt_token_ids)
        out_tok = len(out0.outputs[0].token_ids)
        tok_s = out_tok / elapsed
        run_rec = {
            "run": r + 1,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "elapsed_s": round(elapsed, 4),
            "tok_per_s": round(tok_s, 2),
        }
        # Capture optional vLLM request metrics if populated
        m = getattr(out0, "metrics", None)
        if m is not None:
            first_t = getattr(m, "first_token_time", None)
            arrival_t = getattr(m, "arrival_time", None)
            fin_t = getattr(m, "finished_time", None)
            if first_t and arrival_t and first_t > arrival_t:
                run_rec["ttft_s"] = round(first_t - arrival_t, 4)
            if fin_t and first_t and fin_t > first_t and out_tok > 1:
                run_rec["decode_only_tok_per_s"] = round((out_tok - 1) / (fin_t - first_t), 2)
        single_runs.append(run_rec)
        print(f"[WORKER] Single run {r+1}: {out_tok} tok in {elapsed:.3f}s = {tok_s:.2f} tok/s", flush=True)

    # 6. Concurrent 8-request benchmark (repeat 3x)
    smi_peak_mib = smi_after_load.get("memory_used_mib", 0)
    conc_runs = []
    for r in range(BENCH_CONFIG["concurrent_repeats"]):
        t0 = time.perf_counter()
        outputs = llm.generate(prompts, sp, use_tqdm=False)
        elapsed = time.perf_counter() - t0
        smi_now = query_nvidia_smi()
        if smi_now.get("memory_used_mib", 0) > smi_peak_mib:
            smi_peak_mib = smi_now["memory_used_mib"]
        total_in = sum(len(o.prompt_token_ids) for o in outputs)
        total_out = sum(len(o.outputs[0].token_ids) for o in outputs)
        out_tps = total_out / elapsed
        tot_tps = (total_in + total_out) / elapsed
        conc_runs.append(
            {
                "run": r + 1,
                "batch_size": len(prompts),
                "total_input_tokens": total_in,
                "total_output_tokens": total_out,
                "elapsed_s": round(elapsed, 4),
                "output_tok_per_s": round(out_tps, 2),
                "total_tok_per_s": round(tot_tps, 2),
            }
        )
        print(
            f"[WORKER] Concurrent-8 run {r+1}: {total_out} out tok in {elapsed:.3f}s = {out_tps:.2f} out tok/s",
            flush=True,
        )

    res = {
        **model_cfg,
        "status": "ok",
        "backend": "vllm",
        "download_time_s": download_time_s,
        "load_time_s": load_time_s,
        "vram_before_mib": smi_before.get("memory_used_mib"),
        "vram_total_allocated_mib": smi_peak_mib,
        "vram_total_allocated_gib": round(smi_peak_mib / 1024.0, 2) if smi_peak_mib else None,
        "actual_input_tokens": single_runs[0]["input_tokens"],
        "actual_output_tokens": single_runs[0]["output_tokens"],
        "single_runs": single_runs,
        "single_median_tok_per_s": round(statistics.median([x["tok_per_s"] for x in single_runs]), 2),
        "single_median_latency_s": round(statistics.median([x["elapsed_s"] for x in single_runs]), 3),
        "concurrent8_runs": conc_runs,
        "concurrent8_median_out_tok_per_s": round(
            statistics.median([x["output_tok_per_s"] for x in conc_runs]), 2
        ),
        "concurrent8_median_total_tok_per_s": round(
            statistics.median([x["total_tok_per_s"] for x in conc_runs]), 2
        ),
        "concurrent8_median_latency_s": round(statistics.median([x["elapsed_s"] for x in conc_runs]), 3),
    }

    if all("ttft_s" in x for x in single_runs):
        res["single_median_ttft_s"] = round(statistics.median([x["ttft_s"] for x in single_runs]), 4)
    if all("decode_only_tok_per_s" in x for x in single_runs):
        res["single_median_decode_tok_per_s"] = round(
            statistics.median([x["decode_only_tok_per_s"] for x in single_runs]), 2
        )

    result_file.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    del llm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_worker_transformers(model_cfg: dict, result_file: Path):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    repo_id = model_cfg["id"]
    print(f"\n[WORKER] Starting transformers fallback benchmark for {repo_id}", flush=True)

    t_dl0 = time.perf_counter()
    local_dir = snapshot_download(repo_id=repo_id)
    download_time_s = round(time.perf_counter() - t_dl0, 2)

    tokenizer = AutoTokenizer.from_pretrained(local_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    prompts, _ = build_exact_prompts(
        tokenizer,
        BENCH_CONFIG["target_input_tokens"],
        BENCH_CONFIG["concurrent_batch_size"],
    )

    dtype = torch.bfloat16 if model_cfg["dtype"] == "bfloat16" else torch.float16
    t_load0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        local_dir,
        torch_dtype=dtype,
        device_map="cuda",
        trust_remote_code=True,
    )
    model.eval()
    torch.cuda.synchronize()
    load_time_s = round(time.perf_counter() - t_load0, 2)
    weights_gib = round(torch.cuda.memory_allocated() / (1024**3), 2)

    # Warmup
    w_in = tokenizer([prompts[0]], return_tensors="pt").to("cuda")
    with torch.inference_mode():
        _ = model.generate(**w_in, max_new_tokens=16, min_new_tokens=16, do_sample=False)
    torch.cuda.synchronize()

    # Single 3x
    single_runs = []
    s_in = tokenizer([prompts[0]], return_tensors="pt").to("cuda")
    in_len = s_in["input_ids"].shape[1]
    for r in range(BENCH_CONFIG["single_repeats"]):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model.generate(
                **s_in,
                max_new_tokens=BENCH_CONFIG["output_tokens"],
                min_new_tokens=BENCH_CONFIG["output_tokens"],
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        out_tok = out.shape[1] - in_len
        single_runs.append(
            {
                "run": r + 1,
                "input_tokens": int(in_len),
                "output_tokens": int(out_tok),
                "elapsed_s": round(elapsed, 4),
                "tok_per_s": round(out_tok / elapsed, 2),
            }
        )

    # Concurrent 8x (batched generate)
    c_in = tokenizer(prompts, return_tensors="pt", padding=True).to("cuda")
    c_in_len = c_in["input_ids"].shape[1]
    conc_runs = []
    for r in range(BENCH_CONFIG["concurrent_repeats"]):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model.generate(
                **c_in,
                max_new_tokens=BENCH_CONFIG["output_tokens"],
                min_new_tokens=BENCH_CONFIG["output_tokens"],
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        total_out = int((out.shape[1] - c_in_len) * len(prompts))
        total_in = int(c_in["attention_mask"].sum().item())
        conc_runs.append(
            {
                "run": r + 1,
                "batch_size": len(prompts),
                "total_input_tokens": total_in,
                "total_output_tokens": total_out,
                "elapsed_s": round(elapsed, 4),
                "output_tok_per_s": round(total_out / elapsed, 2),
                "total_tok_per_s": round((total_in + total_out) / elapsed, 2),
            }
        )

    peak_gib = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
    smi = query_nvidia_smi()
    res = {
        **model_cfg,
        "status": "ok",
        "backend": "transformers",
        "download_time_s": download_time_s,
        "load_time_s": load_time_s,
        "model_weights_vram_gib": weights_gib,
        "vram_peak_gib": peak_gib,
        "vram_total_allocated_mib": smi.get("memory_used_mib"),
        "vram_total_allocated_gib": round(smi["memory_used_mib"] / 1024.0, 2) if smi.get("memory_used_mib") else peak_gib,
        "actual_input_tokens": single_runs[0]["input_tokens"],
        "actual_output_tokens": single_runs[0]["output_tokens"],
        "single_runs": single_runs,
        "single_median_tok_per_s": round(statistics.median([x["tok_per_s"] for x in single_runs]), 2),
        "single_median_latency_s": round(statistics.median([x["elapsed_s"] for x in single_runs]), 3),
        "concurrent8_runs": conc_runs,
        "concurrent8_median_out_tok_per_s": round(
            statistics.median([x["output_tok_per_s"] for x in conc_runs]), 2
        ),
        "concurrent8_median_total_tok_per_s": round(
            statistics.median([x["total_tok_per_s"] for x in conc_runs]), 2
        ),
        "concurrent8_median_latency_s": round(statistics.median([x["elapsed_s"] for x in conc_runs]), 3),
    }
    result_file.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")


def parse_vllm_memory_logs(log_text: str):
    """Extract exact model weights GiB, weight-load seconds, and KV cache GiB from vLLM logs."""
    clean = re.sub(r"\x1b\[[0-9;]*[a-zA-Z]", "", log_text)
    extra = {}
    # Pattern 1: Model loading took 15.2654 GiB memory and 8.1234 seconds
    m1 = re.search(
        r"(?:Model loading|Loading model weights) took\s+([0-9.]+)\s+Gi?B(?:\s+memory)?(?:\s+and\s+([0-9.]+)\s+seconds)?",
        clean,
    )
    if m1:
        extra["model_weights_vram_gib"] = round(float(m1.group(1)), 2)
        if m1.group(2):
            extra["weights_load_only_s"] = round(float(m1.group(2)), 2)
    # Pattern 2: Available KV cache memory: 3.45 GiB
    m2 = re.search(r"Available KV cache memory:\s+([0-9.]+)\s+Gi?B", clean)
    if m2:
        extra["kv_cache_vram_gib"] = round(float(m2.group(1)), 2)
    # Pattern 3: GPU KV cache size: 123,456 tokens
    m3 = re.search(r"GPU KV cache size:\s+([0-9,]+)\s+tokens", clean)
    if m3:
        extra["kv_cache_max_tokens"] = int(m3.group(1).replace(",", ""))
    return extra


def cleanup_hf_cache(repo_id: str):
    """Delete HF hub cache for repo_id to keep Colab VM disk usage bounded."""
    hub_dir = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    folder = hub_dir / ("models--" + repo_id.replace("/", "--"))
    if folder.exists():
        shutil.rmtree(folder, ignore_errors=True)
        print(f"[ORCH] Cleaned cache: {folder.name}", flush=True)


def run_orchestrator(out_path: Path, backend: str, indices: list[int], keep_cache: bool):
    env_info = collect_environment(backend)
    results = []
    if out_path.exists():
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
            results = existing.get("results", [])
        except Exception:
            results = []

    done_ids = {r["id"] for r in results if r.get("status") == "ok"}

    for idx in indices:
        cfg = MODELS[idx]
        if cfg["id"] in done_ids:
            print(f"[ORCH] Skipping already completed model: {cfg['id']}", flush=True)
            continue

        tmp_file = Path(f"/tmp/bench_worker_{idx}.json")
        if tmp_file.exists():
            tmp_file.unlink()

        cmd = [
            sys.executable,
            os.path.abspath(__file__),
            "--worker",
            str(idx),
            "--backend",
            backend,
            "--worker-out",
            str(tmp_file),
        ]
        print(f"\n{'='*70}\n[ORCH] Running [{idx+1}/{len(MODELS)}]: {cfg['label']} ({cfg['id']})\n{'='*70}", flush=True)

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        log_lines = []
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log_lines.append(line)
        proc.wait()
        full_log = "".join(log_lines)

        if proc.returncode == 0 and tmp_file.exists():
            rec = json.loads(tmp_file.read_text(encoding="utf-8"))
            if backend == "vllm":
                rec.update(parse_vllm_memory_logs(full_log))
            # Replace any prior failed attempt for same id
            results = [r for r in results if r.get("id") != cfg["id"]]
            results.append(rec)
            print(
                f"[ORCH] DONE {cfg['label']}: load={rec['load_time_s']}s, "
                f"weights_vram={rec.get('model_weights_vram_gib')} GiB, "
                f"single={rec['single_median_tok_per_s']} tok/s, "
                f"conc8={rec['concurrent8_median_out_tok_per_s']} tok/s",
                flush=True,
            )
        else:
            tail = "\n".join(log_lines[-25:])
            results = [r for r in results if r.get("id") != cfg["id"]]
            results.append(
                {
                    **cfg,
                    "status": "error",
                    "backend": backend,
                    "returncode": proc.returncode,
                    "error_tail": tail[-1500:],
                }
            )
            print(f"[ORCH] FAILED {cfg['label']} (rc={proc.returncode})", flush=True)

        # Save incremental results immediately
        payload = {
            "environment": env_info,
            "config": BENCH_CONFIG,
            "results": results,
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

        if not keep_cache:
            cleanup_hf_cache(cfg["id"])

    print(f"\n[ORCH] All done! Saved results to {out_path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="/content/results.json")
    parser.add_argument("--backend", choices=["auto", "vllm", "transformers"], default="auto")
    parser.add_argument("--models", default="", help="Comma-separated model indices, e.g. 0,1,2")
    parser.add_argument("--keep-cache", action="store_true")
    parser.add_argument("--worker", type=int, default=None)
    parser.add_argument("--worker-out", default="/tmp/bench_worker.json")
    args = parser.parse_args()

    backend = args.backend
    if backend == "auto":
        try:
            import vllm  # noqa: F401

            backend = "vllm"
        except Exception:
            backend = "transformers"

    if args.worker is not None:
        cfg = MODELS[args.worker]
        if backend == "vllm":
            run_worker_vllm(cfg, Path(args.worker_out))
        else:
            run_worker_transformers(cfg, Path(args.worker_out))
        return

    if args.models:
        indices = [int(x.strip()) for x in args.models.split(",") if x.strip()]
    else:
        indices = list(range(len(MODELS)))

    run_orchestrator(Path(args.out), backend, indices, args.keep_cache)


if __name__ == "__main__":
    main()
