<div align="center">
  <img src="assets/preview-banner.png" alt="Hy4.1-Flash v1.2 on Hyperflare with EXL3, by Lasse (@lasse_ai) and Niklas Lenz (@niklaslenz_ai)" width="100%" />
  <br /><br />
  <a href="https://aktorlab.com"><img src="https://img.shields.io/badge/Aktor_Lab-070D1A?style=for-the-badge" alt="Aktor Lab" /></a>
  <a href="https://huggingface.co/tencent/Hy4.1-flash"><img src="https://img.shields.io/badge/Tencent-Hy4.1--flash-0055E9?style=for-the-badge" alt="Tencent Hy4.1-flash" /></a>
  <a href="https://huggingface.co/aktor-lab/Hy4.1-Flash-EXL3-4.0bpw"><img src="https://img.shields.io/badge/EXL3-v1.2-FF4D00?style=for-the-badge" alt="EXL3 v1.2" /></a>
  <a href="https://x.com/lasse_ai"><img src="https://img.shields.io/badge/@lasse__ai-F4F4F6?style=for-the-badge" alt="@lasse_ai" /></a>
  <a href="https://x.com/niklaslenz_ai"><img src="https://img.shields.io/badge/@niklaslenz__ai-F4F4F6?style=for-the-badge" alt="@niklaslenz_ai" /></a>
</div>

# Hy4.1-Flash EXL3 on Hyperflare (v1.2)

**v1.2 Release** · Equal collaborators [Lasse (@lasse_ai)](https://x.com/lasse_ai) and [Niklas Lenz (@niklaslenz_ai)](https://x.com/niklaslenz_ai)

Serve [Tencent Hy4.1-flash](https://huggingface.co/tencent/Hy4.1-flash) on one RTX PRO 6000 Blackwell or DGX Spark GB10. Candidate B keeps the language backbone, DFly2.1 drafter and SigLIP2 vision encoder in **78.97 GiB**. The four BF16 Engram tables stream from NVMe, leaving room for FP8 MLA KV at up to **1,048,576 tokens** (allocating `1,131,264` KV slots on RTX PRO 6000 and `2,672,512` M1 / `2,653,312` d3 KV tokens on DGX Spark GB10).

The installer builds directly from the two public upstream repositories ([NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference) and [local-inference-lab/hyperflare-blackwell-recipes](https://github.com/local-inference-lab/hyperflare-blackwell-recipes)) plus the verified SHA-256 and `git write-tree` pinned v1.2 patches bundled under [patches/](patches/install-pins.json). [Engine metadata](ENGINE_PIN.json) records the exact public bases, patch digests, reconstructed tree hashes and qualification receipts for both GPUs (RTX PRO 6000 at v1.2; DGX Spark GB10 pinned at verified v1.1 `dae2fe11`).

> [!IMPORTANT]
> **Blackwell-Only & Local NVMe Check (run before downloading ~212 GB)**
>
> - **Blackwell-only GPU**: requires `sm_120` (RTX PRO 6000 Blackwell 96 GB, x86-64) or `sm_121` (DGX Spark GB10 121 GiB UMA, Arm64) with compute capability `>= 12.0` and CUDA Toolkit `13.0+`. Pre-Blackwell GPUs (`RTX 4090`, `3090`, `A100`, `H100`) and 16-32 GB consumer cards are unsupported. Run `./install.sh --check` FIRST so you do not waste a ~212 GB download.
> - **Local NVMe SSD required**: keep at least `220 GiB` free on a local NVMe SSD for the ~85 GB EXL3+DFly6 checkpoint from `aktor-lab/Hy4.1-Flash-EXL3-4.0bpw`, the ~127 GB (118.02 GiB) of four unmodified upstream BF16 SSD-Engram shards from `tencent/Hy4.1-flash`, the exported core and the disk prefix cache. **Do NOT place `--dir` or Engram shards on HDD or NAS/network mounts.**
> - **Host RAM offloading (coming soon)**: 32 GB VRAM + host RAM expert offloading is not currently supported and remains a reserved future slot (`optional_offload_32gb` in [ENGINE_PIN.json](ENGINE_PIN.json) and [recipes/README.md](recipes/README.md)) pending verified 32 GB cap qualification receipts.

## Quick Start

From this checkout, preview either profile on a CPU-only machine.

```bash
./install.sh --dry-run --gpu pro6000
./install.sh --dry-run --gpu spark
```

On the target host, use Linux with CUDA Toolkit 13.0+, Git, Python 3, `uv` with Python 3.12, Rust `cargo`, the `hf` CLI and at least 220 GiB free on a local NVMe SSD. Allow extra space for the build, exported core and disk prefix cache. Run the preflight check first, then launch the installer.

```bash
./install.sh --check
./install.sh
```

The installer checks the GPU, clones the public upstream engine and recipes bases, verifies each bundled patch digest and reconstructed `git write-tree`, builds the engine, downloads the 11 consolidated EXL3+DFly6 shards (~85 GB / 84.98 GB) from [Candidate B](https://huggingface.co/aktor-lab/Hy4.1-Flash-EXL3-4.0bpw) plus the four unmodified BF16 Engram shards (~127 GB / 118.02 GiB) directly from [tencent/Hy4.1-flash](https://huggingface.co/tencent/Hy4.1-flash) at pinned revision `e08355106a4203e212bc512c809912a28d2509ff`, verifies SHA-256 checksums, exports the core and starts an OpenAI-compatible endpoint at `http://127.0.0.1:8000/v1`. Use `--dir` to select a local NVMe workspace, `--export-only` to stop before serving, or `--skip-checksums` to skip hashing on repeat runs. It leaves drivers and CUDA untouched.

### Weight download and upstream Engram sourcing

We fetch the four BF16 Engram tables directly from Tencent rather than duplicating and re-hosting 127 GB of bit-identical upstream weights. That keeps `aktor-lab/Hy4.1-Flash-EXL3-4.0bpw` focused on our 84.98 GB EXL3 + Hessian DFly6 checkpoint and metadata. Both downloads target the same `--local-dir` with zero filename collision (`model-00001-of-00011.safetensors` through `model-00011-of-00011.safetensors` vs `model-00{001,040,072,102}-of-00132.safetensors`):

```bash
model="$PWD/.hy41-flash/weights/Hy4.1-Flash-EXL3-4.0bpw"
hf download aktor-lab/Hy4.1-Flash-EXL3-4.0bpw --local-dir "$model"
hf download tencent/Hy4.1-flash \
  --revision e08355106a4203e212bc512c809912a28d2509ff \
  --include model-00001-of-00132.safetensors \
  --include model-00040-of-00132.safetensors \
  --include model-00072-of-00132.safetensors \
  --include model-00102-of-00132.safetensors \
  --local-dir "$model"
python3 scripts/check_checkpoint.py "$model" dfly6 \
  --link-engram --verify-checksums --pin ENGINE_PIN.json
```

Hyperflare resolves whichever shard filenames `model.safetensors.index.json` lists. If an index maps Engram tensors directly to `model-00*-of-00132.safetensors`, zero symlinks are created; if an index references legacy `ngram_bf16_0X_model-00*-of-00132.safetensors` names, `check_checkpoint.py --link-engram` creates deterministic relative symlinks automatically before verifying `SHA256SUMS.txt` (when present) and all four pinned upstream Engram digests from [ENGINE_PIN.json](ENGINE_PIN.json).

| Profile | Memory | Verified v1.1 Serve Flags | Launch |
| --- | --- | --- | --- |
| RTX PRO 6000 Blackwell · `sm_120a` | 96 GiB discrete | `--gpus 0 --embedding-table-storage disk --kv-cache-limit memory --prefix-cache-disk ./.hy41-flash/prefix_cache --mtp-draft-tokens 3` (`0` for M1) | [start-rtx-pro-6000.sh](recipes/start-rtx-pro-6000.sh) |
| DGX Spark GB10 · `sm_121a` | 121 GiB UMA · Arm64 | `--gpus 0 --embedding-table-storage disk --embedding-table-cache-size 512M --memory-limit -10G --kv-cache-limit auto --mtp-draft-tokens 3` (`0` for M1; omits `--context` and `--mtp-adaptive-verification`) | [start-dgx-spark-tp1.sh](recipes/start-dgx-spark-tp1.sh) |

### Out-of-the-box defaults (ON by default)

Both profiles ship ready for long-context agentic serving without extra tuning flags:

- **SigLIP2 vision**: enabled by default (never `--no-vision`).
- **Large shared FP8 KV pool**: RTX PRO 6000 defaults to `--kv-cache-limit memory` (`1,131,264` KV slots / `9.5 GiB`); DGX Spark defaults to `--embedding-table-cache-size 512M --memory-limit -10G --kv-cache-limit auto` (`2,672,512` M1 / `21.6 GiB` and `2,653,312` d3 / `21.4 GiB` FP8 KV tokens). Both cover the exported native `1,048,576` context. Context length and adaptive DFly2.1 verification are embedded in the exported core (never pass `--context` or `--mtp-adaptive-verification` to `flare run`).
- **Local NVMe disk prefix caching**: enabled via `--prefix-cache-disk` (`<dir>/prefix_cache`) and `[paths] prefix_cache` in `export-config.toml` (pass `--prefix-cache-disk off` to disable, or `--prefix-cache-memory 16G` for an optional host-RAM warm tier on discrete-GPU hosts).
- **Adaptive DFly2.1 depth-3 drafting**: `dfly6` with `--speculative-method dfly21 --mtp-draft-tokens 3` (`--mtp-draft-tokens 0` on `flare run` for plain M1 decode) and adaptive `confidence_head_with_lc`.
- **0 B VRAM SSD-Engram**: `--engram-storage disk` at export and `--embedding-table-storage disk` at serve stream the four BF16 Engram shards from local NVMe.
- **Wire-11 tool calling**: `HY_V4_ARGUMENT_TAGS` (`<tool_calls:opensource>`).
- **DGX Spark `-10G` unified-memory headroom**: applied automatically on `spark` (`--memory-limit -10G`) to qualify `2.65M+` FP8 KV tokens with low process VmSwap (`8.26 MiB` d3 / `36.39 MiB` M1 peak).

See the [recipe flags](recipes/README.md) and [manual setup and verification guide](docs/MANUAL_INSTALL.md) for public base + patch reconstruction, alternate drafters and `aktor-verify`.

## Model architecture

Hy4.1-Flash has 220B total parameters, with 11.3B active for text plus 0.43B for vision. Its 155.5B language backbone combines one dense layer and 41 LatentMoE layers. Each MoE layer routes to 16 of 512 experts plus one shared expert. The backbone uses hidden size 3,072, a 120,832-token vocabulary and four iHC residual streams.

| Component | Configuration |
| --- | --- |
| Hybrid attention | 1:3 Sparse IndexPool (top-2048) and SWA-512 |
| N-gram Engram | 63.5B parameters, BF16 tables at layers 1, 11, 21 and 31 |
| Vision | SigLIP2-So400m-Patch16-Res512, 27 layers, hidden size 1,152 |
| Drafting | 0.85B DFly2.1, five layers, adaptive `confidence_head_with_lc` |

## Candidate B fidelity (v1.2)

The 4.0 bpw EXL3 MUL1 anchor plus four sparse overlays gives **4.1821 effective bpw**. KL measures divergence from the BF16 oracle. Lower is better.

| Evaluation | Anchor KL | Candidate B KL | Change / Top-1 |
| --- | ---: | ---: | ---: |
| Reused `heldout_240` · BF16 KV | 0.006661 | 0.005750 | -13.67% |
| Reused `heldout_240` · Q8 KV | 0.006647 | 0.005812 | -12.57% |
| Reused `vision_200` · BF16 ViT | 0.044244 | 0.018605 | -57.95% |
| Fresh `fresh_confirm_72` · ExLlamaV3 BF16 KV | 0.010416 | 0.009132 | -12.32% |
| Fresh `fresh_confirm_72` · ExLlamaV3 Q8 KV | 0.010418 | 0.009390 | -9.87% |
| Fresh `fresh_confirm_72` · RTX v1.2 Hyperflare FP8 KV (72 items, 37,556 pos) | No paired anchor | 0.009719 | 96.837% top-1 |
| Fresh `fresh_confirm_72` · RTX v1.2 sensitivity excl. `fresh0027`, `fresh0042` (70 items, 35,419 pos) | No paired anchor | 0.010137 | 96.745% top-1 |
| Fresh `fresh_confirm_72` · Spark v1.1 Hyperflare FP8 KV (72 items, 37,556 pos) | No paired anchor | 0.009757 | 97.002% top-1 |
| Fresh `fresh_confirm_72` · Spark v1.1 sensitivity excl. `fresh0027`, `fresh0042` (70 items, 35,419 pos) | No paired anchor | 0.010188 | 96.923% top-1 |

On v1.2, RTX PRO 6000 matched v1.1 on `kl_bf16` FP8 KV (`0.009719` vs v1.1 `0.009718`, `delta = +0.000000`, 95% CI `[-0.000004, +0.000004]`, identical `36,368/37,556` top-1 matches; vs RC1 `0.009756`, `delta = -0.000037`). DGX Spark GB10 remains pinned at verified v1.1 (`0.009757` vs RC1 `0.009953`, `delta = -0.000195`). Both splits report the 2-item partial-overlap sensitivity (`fresh72` vs `fresh70` excluding `fresh0027` and `fresh0042`, which have partial scored-span 24-gram overlap with `heldout_240`; zero overlaps vs `calib_640` and zero ID or exact-hash overlaps vs `heldout_240`). [Benchmarks](BENCHMARKS.md) covers the split audit, confidence intervals, per-domain throughput and engine comparison.

## Memory budget

| Component | Resident memory | Storage and context |
| --- | ---: | --- |
| Candidate B backbone | 77.456 GiB | EXL3 MUL1 |
| DFly2.1 | 0.640 GiB | EXL3 6.0 bpw |
| SigLIP2 | ~0.87 GiB | BF16 vision |
| **Full resident stack** | **78.97 GiB** | Before KV and runtime allocations |
| BF16 SSD-Engram | **0 B VRAM** | 118.02 GiB (~127 GB) across four shards on local NVMe |
| RTX PRO 6000 FP8 MLA KV | 9.5 GiB | `1,131,264` KV slots (`1,048,576` context), sampled VRAM peak `95,177.0 MiB` (`0.0 MiB` post-vision delta, `97,887 MiB` total) |
| DGX Spark FP8 MLA KV (`--memory-limit -10G`) | 21.6 GiB (M1) / 21.4 GiB (d3) | `2,672,512` (`2.67M`, M1) / `2,653,312` (`2.65M`, d3) FP8 KV tokens, startup `12.9s` M1 / `12.4s` d3, sampled peak memory `111.90 GiB` M1 / `112.13 GiB` d3 (`0.0 MiB` post-vision delta) |

### DGX Spark unified-memory headroom (`--memory-limit -10G`)

DGX Spark GB10 uses a single copy of the model in its 121 GiB unified memory pool, shared between the GPU, Linux OS and the page cache for the 127 GB NVMe SSD-Engram shards. `install.sh` automatically sets `--gpus 0 --embedding-table-storage disk --embedding-table-cache-size 512M --memory-limit -10G --kv-cache-limit auto --mtp-draft-tokens 3` on `spark` (and explicitly omits `--context` and `--mtp-adaptive-verification`). Under v1.1, explicit `-10G` headroom allocates `2,672,512` (`2.67M`, `21.6 GiB`) FP8 KV tokens on M1 and `2,653,312` (`2.65M`, `21.4 GiB`) on d3. DGX Spark v1.1 runs are not swap-free; live runs measured low process VmSwap peaks of `8.26 MiB` (d3) and `36.39 MiB` (M1), alongside host paging of `62,790` pages in / `10,349` pages out on d3 (`127,008` pages in / `0` pages out on M1).

## Agentic coding harnesses and tool calling

Hy4.1-Flash uses Helios wire-11 `HY_V4_ARGUMENT_TAGS` (`<tool_calls:opensource>`). Keep three request details in mind when wiring agentic coding harnesses (OpenAI-compatible `/v1/chat/completions`):

1. **`reasoning_effort` and `max_tokens`**: the default `"high"` reasoning mode spends thinking tokens before emitting tool calls or final text. Use generous `max_tokens` (`>= 1024-2048`+) when `reasoning_effort` is `"high"` so thinking does not exhaust the budget before the tool call is emitted, or pass `"reasoning_effort": "no_think"` for fast low-budget (`256`-token) tool calls.
2. **OpenAI `strict: true` tool schemas**: when a tool sets `"strict": true`, every property in `parameters.properties` MUST be listed in `parameters.required` (use nullable types such as `["string", "null"]` for optional arguments, or set `"strict": false`). Omitting any property from `required` with `strict: true` returns HTTP 400.
3. **Deterministic greedy parity**: exact same-build M1/d3 parity requires explicit greedy sampling parameters (`"temperature": 0, "top_k": 1, "top_p": 1`, with `"seed": 0` on RTX or `"seed": 42` on Spark). Do not assume default-sampling parity when `top_k` is omitted.

See [docs/MANUAL_INSTALL.md](docs/MANUAL_INSTALL.md) for runnable `curl` examples covering both modes, greedy sampling payloads and strict vs non-strict tool schemas.

## Live performance (v1.2)

| Live Hyperflare metric | RTX PRO 6000 Blackwell (`sm_120a`, v1.2) | DGX Spark GB10 (`sm_121a`, TP1, v1.1) |
| --- | --- | --- |
| Decode (tok/s) | 113.82 -> 155.29 tok/s (1.364x, DFly2.1 d3, cap-256) | 23.245 -> 33.48 tok/s (1.440x, DFly2.1 d3, 5-domain) |
| Latency (ms/round) | 8.785 -> 13.515 ms/round | 43.020 -> 64.025 ms/round |
| Tau (tok/round) | 2.1020 (40/40 exact, 9,476/9,476 IDs) | 2.1436 (20/20 prompts, 4,588/4,588 IDs exact) |
| Concurrency | 258.44 -> 255.13 tok/s (cold c=16 wall E2E, 16/16 exact) | 73.88 M1 / 72.39 d3 tok/s (c=16 mixed 8-slot wall E2E; c=32 75.49 / 73.81) |
| Prefill (tok/s) | 4,180.49 M1 / 4,143.46 d3 tok/s (cold M=2048; 10k 2,210.66 / 2,223.40) | 524.86 M1 / 532.89 d3 tok/s (cold M=2048; 5-domain 466.47 / 448.64) |

All RTX PRO 6000 v1.2 gates passed after clean `sm_120a` rebuild and re-export with the single-owner BF16 MQA16 `sm_m` WAR fix (canonical static `5/5`, live `6/6`, `fresh40_256` `40/40` / `9,476/9,476` IDs, `disjoint30` `30/30` / `3,840/3,840` IDs, cold prefill `M=2048` `4,180.49 M1 / 4,143.46 d3 tok/s` = `1.446x / 1.448x` vs v1.1, warm prefill `M=2048` `4,167.45 / 4,146.31 tok/s`, matched cold concurrency `c=1..32` `61/61` exact, and full 72-prompt FP8 KV KL `0.009719`). Isolated `compute-sanitizer` verification of the BF16 MQA16 WAR fix was executed on `sm_121a` only; no direct RTX sanitizer claim is made. All DGX Spark GB10 v1.1 gates remain verified on core `a49415ae` with ARM64 binary `57a10840` (canonical static `5/5`, live `6/6`, structured `11/11`, `4,588/4,588` exact output tokens across `20/20` prompts, `2.03x` M1 / `2.18x` d3 5-domain decode vs RC1, `8.79x` M1 / `8.33x` d3 matched 5-domain prefill (`466.47 / 448.64` vs RC1 `53.08 / 53.84 tok/s`), `12/12` exact cold prefill ladder trials (`524.86 / 532.89 tok/s` at `M=2048`), `61/61` exact mixed-cache concurrency rows).

### Honest qualification disclosures

- **Explicit greedy sampling**: parity receipts use explicit `temperature=0, top_k=1, top_p=1` (`seed=0` RTX, `seed=42` Spark); default-sampling parity is not claimed when `top_k` is omitted.
- **RTX matched COLD concurrency ratios only**: RTX concurrency comparisons vs v1.1 cite matched COLD wall E2E ratios only (`c=16` `258.44 / 255.13`, `1.065x / 1.048x`; `c=32` `234.36 / 233.02`, `1.083x / 1.081x`). Warm `c=16` and `c=32` speed ratios are excluded because prefix-cache reuse differed across arms/builds.
- **BF16 MQA16 WAR fix sanitizer scope**: isolated `compute-sanitizer` (`memcheck`, `racecheck`, `synccheck`) verification of the single-owner `sm_m` patch (`hy41_fast_ops.cu` `778f0fd7`) ran on `sm_121a` only; RTX `sm_120a` verification covers clean zero-spill rebuild, runtime `.so` SHA-256 attestation, affected-kernel parity (including split-K), live acceptance, locked suite, disjoint confirmation and full 72-prompt FP8 KV KL without claiming direct RTX sanitizer execution.
- **DGX Spark swap & host paging**: DGX Spark v1.1 runs are not swap-free; live runs measured low process VmSwap peaks of `8.26 MiB` (d3) and `36.39 MiB` (M1), alongside host paging of `62,790` pages in / `10,349` pages out on d3 (`127,008` pages in / `0` pages out on M1).
- **Earlier Spark 48-vs-40 snapshot eviction miss**: both RC1 and v1.1 allocate `40` shared snapshot slots; the earlier `3,396`-token prefix miss occurred after `48` snapshots from the 20-prompt 5-domain run competed for those `40` slots (fresh starts hit `3,372/3,396` tokens and long-cache hit `5,184` tokens).
- **TF32 18-ULP unit diagnostic**: `stage3_tf32_worst_outlier_swa_s64_p0` recorded abs err `0.00013507` (`18 ULP`), which fails under the original `1-ULP` criterion (the 3-way FP32 audit and all live/KL gates passed).
- **2-item KL overlap sensitivity**: both GPUs disclose `fresh72` alongside `fresh70` excluding `fresh0027` and `fresh0042` (`0.009719` vs `0.010137` on RTX v1.2; `0.009757` vs `0.010188` on Spark v1.1).

See [BENCHMARKS.md](BENCHMARKS.md) for full tables, per-domain numbers, diagnostics and provenance.

## Engine and licensing

Both runtime and recipes reconstruct deterministically from public upstream commits plus the bundled verified v1.2 patches in [patches/](patches/install-pins.json):

- [NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference) at `bdf5b56842e610a28c72d32d6b3b3f5afd42b9be` + `01-engine-hy-v4-parser.patch`, `02-engine-budget.patch`, `03-engine-lock.patch` -> tree `2a7319eae2fc1818620746647c99707cf517172d` (`8d91a136` equivalent + patch `e372f045`).
- [local-inference-lab/hyperflare-blackwell-recipes](https://github.com/local-inference-lab/hyperflare-blackwell-recipes) at `50f7e6aa9b6c5182331c9f6e1479623bb8222491` + `recipes-rtx.patch` (`sm_120a` v1.2, tree `adc2cdb275ecbf1c7ffd86c5951e77330f0ca2ac`, commit `435502ea`) or `recipes-spark.patch` (`sm_121a` v1.1, tree `1826b661e243d1c8942cb8bb0d8c0746b8c49a62`, commit `dae2fe11`).

See [ENGINE_PIN.json](ENGINE_PIN.json) for all machine-readable digests and receipts.

This repository's code and configuration use [Apache-2.0](LICENSE). The upstream model and derived weights are subject to the [Tencent Hy License, Version 1.0](https://huggingface.co/tencent/Hy4.1-flash/blob/main/LICENSE), including Section 10 MaaS commercial terms. See [NOTICE](NOTICE) for third-party credits and [banner sources](assets/README.md) for the offline renderer.
