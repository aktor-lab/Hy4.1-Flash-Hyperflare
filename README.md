<div align="center">
  <img src="assets/preview-banner.png" alt="Hy4.1-Flash v1.3.1 on Hyperflare with EXL3, by Lasse (@lasse_ai) and Niklas Lenz (@niklaslenz_ai)" width="100%" />
  <br /><br />
  <a href="https://aktorlab.com"><img src="https://img.shields.io/badge/Aktor_Lab-070D1A?style=for-the-badge" alt="Aktor Lab" /></a>
  <a href="https://huggingface.co/tencent/Hy4.1-flash"><img src="https://img.shields.io/badge/Tencent-Hy4.1--flash-0055E9?style=for-the-badge" alt="Tencent Hy4.1-flash" /></a>
  <a href="https://huggingface.co/aktor-lab/Hy4.1-Flash-EXL3-4.0bpw"><img src="https://img.shields.io/badge/EXL3-v1.3.1-FF4D00?style=for-the-badge" alt="EXL3 v1.3.1" /></a>
  <a href="https://x.com/lasse_ai"><img src="https://img.shields.io/badge/@lasse__ai-F4F4F6?style=for-the-badge" alt="@lasse_ai" /></a>
  <a href="https://x.com/niklaslenz_ai"><img src="https://img.shields.io/badge/@niklaslenz__ai-F4F4F6?style=for-the-badge" alt="@niklaslenz_ai" /></a>
</div>

# Hy4.1-Flash EXL3 on Hyperflare (v1.3.1)

**v1.3.1 Release** · Equal collaborators [Lasse (@lasse_ai)](https://x.com/lasse_ai) and [Niklas Lenz (@niklaslenz_ai)](https://x.com/niklaslenz_ai)

Serve [Tencent Hy4.1-flash](https://huggingface.co/tencent/Hy4.1-flash) on one RTX PRO 6000 Blackwell or DGX Spark GB10. Candidate B keeps the language backbone, DFly2.1 drafter and SigLIP2 vision encoder in **78.97 GiB**. The four BF16 Engram tables stream from NVMe, leaving room for FP8 MLA KV at up to **1,048,576 tokens** (allocating `1,131,264` KV slots on RTX PRO 6000 and `2,676,608` clean-start KV tokens on DGX Spark GB10 v1.3.1; v1.1 ref `2,672,512` M1 / `2,653,312` d3).

The installer builds directly from the two public upstream repositories ([NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference) and [local-inference-lab/hyperflare-blackwell-recipes](https://github.com/local-inference-lab/hyperflare-blackwell-recipes)) plus the verified SHA-256 and `git write-tree` pinned v1.3.1 patches bundled under [patches/](patches/install-pins.json). [Engine metadata](ENGINE_PIN.json) records the exact public bases, patch digests, reconstructed tree hashes and qualification receipts for both GPUs (RTX PRO 6000 `ea2b841d` v1.3 and DGX Spark GB10 `23bb1a2d` v1.3.1).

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

## Candidate B fidelity (v1.3.1)

The 4.0 bpw EXL3 MUL1 anchor plus four sparse overlays gives **4.1821 effective bpw**. KL measures divergence from the BF16 oracle. Lower is better.

| Evaluation | Anchor KL | Candidate B KL | Change / Top-1 |
| --- | ---: | ---: | ---: |
| Reused `heldout_240` · BF16 KV | 0.006661 | 0.005750 | -13.67% |
| Reused `heldout_240` · Q8 KV | 0.006647 | 0.005812 | -12.57% |
| Reused `vision_200` · BF16 ViT | 0.044244 | 0.018605 | -57.95% |
| Fresh `fresh_confirm_72` · ExLlamaV3 BF16 KV | 0.010416 | 0.009132 | -12.32% |
| Fresh `fresh_confirm_72` · ExLlamaV3 Q8 KV | 0.010418 | 0.009390 | -9.87% |
| Fresh `fresh_confirm_72` · RTX v1.3 Hyperflare FP8 KV (72 items, 37,556 pos) | No paired anchor | 0.009742 | 96.879% top-1 |
| Fresh `fresh_confirm_72` · RTX v1.3 sensitivity excl. `fresh0027`, `fresh0042` (70 items, 35,419 pos) | No paired anchor | 0.010170 | 96.807% top-1 |
| Fresh `fresh_confirm_72` · Spark v1.3.1 Hyperflare FP8 KV (72 items, 37,556 pos) | No paired anchor | 0.009882 | 96.770% top-1 |
| Fresh `fresh_confirm_72` · Spark v1.3.1 sensitivity excl. `fresh0027`, `fresh0042` (70 items, 35,419 pos) | No paired anchor | 0.010303 | 96.685% top-1 |

On RTX PRO 6000 (`ea2b841d`, v1.3), `fresh72` scored `0.009742` (`96.879%` top-1, `36,384/37,556`; `+0.000023` vs v1.2 `0.009719` / `96.837%`, 95% CI `[-0.000200, +0.000231]`; `-0.000014` vs RC1 `0.009756`) and `fresh70` scored `0.010170` (`96.807%` top-1, `34,288/35,419`; `+0.000033` vs v1.2 `0.010137` / `96.745%`, 95% CI `[-0.000203, +0.000257]`). On DGX Spark GB10 (`23bb1a2d`, v1.3.1, core `ed2db8f6`), `fresh72` scored `0.009882` (`96.770%` top-1; `+0.000125` vs v1.1 `0.009757` / `97.002%`, `-0.000071` vs RC1 `0.009953`, v1.3 Wave-1 ref `0.009862` / `96.903%`) and `fresh70` scored `0.010303` (`96.685%` top-1; `+0.000115` vs v1.1 `0.010188` / `96.923%`, `-0.000082` vs RC1 `0.010386`, v1.3 Wave-1 ref `0.010272` / `96.827%`). Both splits report the 2-item partial-overlap sensitivity (`fresh72` vs `fresh70` excluding `fresh0027` and `fresh0042`, which have partial scored-span 24-gram overlap with `heldout_240`; zero overlaps vs `calib_640` and zero ID or exact-hash overlaps vs `heldout_240`). [Benchmarks](BENCHMARKS.md) covers the split audit, confidence intervals, per-domain throughput and engine comparison.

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

## Live performance (v1.3.1)

| Live Hyperflare metric | RTX PRO 6000 Blackwell (`sm_120a`, v1.3) | DGX Spark GB10 (`sm_121a`, TP1, v1.3.1) |
| --- | --- | --- |
| Decode (tok/s) | 122.55 -> 160.10 tok/s (1.306x, DFly2.1 d3, cap-256) | 23.245 -> 33.48 tok/s v1.1 ref (v1.3.1 paired: +2.2% M1, +1.5% d3) |
| Latency (ms/round) | 8.160 -> 12.830 ms/round | 43.020 -> 64.025 ms/round v1.1 ref (v1.3.1 paired: -2.1% M1, -1.6% d3) |
| Tau (tok/round) | 2.0572 (40/40 exact, 9,390/9,390 IDs) | 2.1436 v1.1 ref (v1.3.1: 20/20 exact, 61/61 conc, 22.85x d3 cache) |
| Concurrency | 288.09 -> 288.16 tok/s (cold c=16 wall E2E, 16/16 exact) | 73.88 M1 / 72.39 d3 tok/s v1.1 ref (v1.3.1 paired: +3.6%/+5.5% c=16) |
| Prefill (tok/s) | 5,979.34 M1 / 5,862.31 d3 tok/s (cold M=2048; 10k 2,814.1 / 2,795.0) | 524.86 M1 / 532.89 d3 tok/s v1.1 ref (v1.3.1: 2.07x M512, 1.70x M2048) |

On RTX PRO 6000 (`sm_120a`, v1.3 commit `ea2b841d`, tree `4a951d01`), clean zero-spill build (`477` kernels, `0` spills), `133/133` CPU pytest, static acceptance `5/5`, `fresh40_256` (`40/40` / `9,390/9,390` exact IDs, M1 `122.55 tok/s` `+8.17%` vs v1.2, d3 `160.10 tok/s` `+3.68%` vs v1.2, `-5.29%` ms/round), cold prefill (`M=512` `3,613.58 / 3,560.64` `+58.80% / +58.58%`, `M=2048` `5,979.34 / 5,862.31` `+50.53% / +49.27%`, `five_domain` `2,553.5 / 2,511.3`, `10k` `2,814.1 / 2,795.0`), cold concurrency (`c=4` `218.65 / 213.50`, `c=8` `260.14 / 260.94`, `c=16` `288.09 / 288.16` `+12.63% / +14.34%`), `fresh72`/`fresh70` FP8 KV KL (`0.009742` / `0.010170`), and LOO ablation all passed directly on `ea2b841d` (core SHA-256 `c88c0959`). On DGX Spark GB10 (`sm_121a`, v1.3.1 commit `23bb1a2d`, tree `c8cbeb37`, core `ed2db8f6`), zero-spill CUDA 13.0 build (`476` funcs, `0` spills), `31/31` pytest, same-day Dec 28 paired ratios vs frozen v1.1 `a49415ae` beat v1.1 at every prefill width (`M=64` `+13.3% / +16.9%`, `M=512` `2.03x / 2.07x`, `M=2048` `1.70x / 1.68x`, `split_5208` `1.35x / 1.61x`, warm `p_pf2048` `1.94x`), every concurrency level (`c=1..16` `+3.6%..+7.3%`, `c=32` `33.36 / 32.95 tok/s`, `61/61` exact), and `five_domain` decode/prefill/E2E (`M1` `+2.18% / 1.62x / 1.22x`, `d3` `+1.47% / 1.57x / 1.23x`, `M1` `-2.13%` / `d3` `-1.60%` ms/round), with both `M1` (`22.53x`) and `d3` (`22.85x`) `3,396`-token `prefix_cache_proof` passing, `-392.32 MiB` device bytes vs v1.1, `20/20` exact parity, `12/12` prefill parity, `6/6` live acceptance, `11/11` structured outputs, and `fresh72`/`fresh70` FP8 KV KL (`0.009882` / `0.010303`).

### Honest qualification disclosures

- **RTX v1.3 verification scope**: verified directly on `ea2b841d`: zero-spill 477-kernel build, 133/133 pytest, static 5/5, `fresh40_256` 40/40, cold prefill `M=512`/`M=2048`/`five_domain`/`long10k`, cold concurrency `c=4`/`8`/`16`, `fresh72`/`fresh70` KL, and LOO ablation. Carried over from v1.2 without re-running on `ea2b841d`: `disjoint30_128`, `c=1`/`c=32`, warm prefill, live 6/6, and Export B cross-export greedy3.
- **DGX Spark v1.3.1 host SW Power Capping & `M=64` fix**: on Dec 28, the test GB10 host accumulated `10,311,491,495 -> 10,946,578,245 us` in `SW Power Capping` on kernel `7.0.0-1019-nvidia` / driver `595.99.02`, throttling immutable v1.1 `a49415ae` ~`1.8x` vs Dec 26 unthrottled reference numbers; all v1.3.1 Spark ratios above are anchored to same-day Dec 28 paired runs (including a 3-way warm-server ablation in a single 10-minute window). Raising the dense dequant-once threshold to `M>=128` flipped cold `M=64` from v1.3's `-12.4%/-10.6%` dip to `+13.3%/+16.9%` vs v1.1 (`139.15 / 140.69` vs `122.84 / 120.35 tok/s`). Both `M1` (`22.53x`) and `d3` (`22.85x`) `3,396`-token `prefix_cache_proof` runs passed cleanly on `23bb1a2d`.
- **Explicit greedy sampling**: parity receipts use explicit `temperature=0, top_k=1, top_p=1` (`seed=0` RTX, `seed=42` Spark); default-sampling parity is not claimed when `top_k` is omitted.
- **RTX matched COLD concurrency ratios only**: RTX concurrency comparisons cite matched COLD wall E2E ratios only (`c=16` v1.3 `288.09 / 288.16`, `+12.63% / +14.34%` vs v1.2 `258.44 / 255.13`; v1.2 `c=32` `234.36 / 233.02`, `1.083x / 1.081x` vs v1.1). Warm `c=16` and `c=32` speed ratios are excluded because prefix-cache reuse differed across arms/builds.
- **BF16 MQA16 WAR fix sanitizer scope**: isolated `compute-sanitizer` (`memcheck`, `racecheck`, `synccheck`) verification of the single-owner `sm_m` patch ran on `sm_121a` only; no direct RTX sanitizer execution is claimed.
- **DGX Spark swap & host paging disclosure**: historical DGX Spark v1.1 runs are not swap-free (`8.26 MiB` d3 / `36.39 MiB` M1 VmSwap peak; `62,790` pages in / `10,349` pages out d3, `127,008` in / `0` out M1). On v1.3.1, all 6 paired warm-ablation runs and `d3` prefill/concurrency/acceptance measured `0.0 MiB` VmSwap and `0` `pswpout`; immediately post-export `M1` started at `294.23 MiB` (`5dom`) / `289.84 MiB` (`conc`) VmSwap with `0.0 MiB` under-load delta and `0` `pswpout`, while `d3` `five_domain` started at `95.47 MiB` with `+12.05 MiB` delta (`2,960` `pswpout`).
- **Earlier Spark 48-vs-40 snapshot eviction miss**: both RC1 and v1.1 allocate `40` shared snapshot slots; the earlier `3,396`-token prefix miss occurred after `48` snapshots from the 20-prompt 5-domain run competed for those `40` slots (fresh starts hit `3,372/3,396` tokens and long-cache hit `5,184` tokens).
- **TF32 18-ULP unit diagnostic**: `stage3_tf32_worst_outlier_swa_s64_p0` recorded abs err `0.00013507` (`18 ULP`), which fails under the original `1-ULP` criterion (the 3-way FP32 audit and all live/KL gates passed).
- **2-item KL overlap sensitivity**: both GPUs disclose `fresh72` alongside `fresh70` excluding `fresh0027` and `fresh0042` (v1.3 RTX: `0.009742` vs `0.010170`; v1.3.1 Spark: `0.009882` vs `0.010303`; v1.3/v1.2/v1.1 refs: `0.009862` vs `0.010272` Spark v1.3, `0.009719` vs `0.010137` RTX v1.2, `0.009757` vs `0.010188` Spark v1.1).

See [BENCHMARKS.md](BENCHMARKS.md) for full tables, per-domain numbers, diagnostics and provenance.

## Engine and licensing

Both runtime and recipes reconstruct deterministically from public upstream commits plus the bundled verified v1.3.3 patches in [patches/](patches/install-pins.json):

- [NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference) at `bdf5b56842e610a28c72d32d6b3b3f5afd42b9be` + `01-engine-hy-v4-parser.patch`, `02-engine-budget.patch`, `03-engine-lock.patch`, `04-engine-hy-v4-streaming-fix.patch`, `05-engine-hy-v4-dupkey-fix.patch` -> tree `7fdf85c26c7765ac75e8c183d96f58ced3a71fee` (`8d91a136` base + budget/lock + HyV4 streaming and duplicate-key parser fixes).
- [local-inference-lab/hyperflare-blackwell-recipes](https://github.com/local-inference-lab/hyperflare-blackwell-recipes) at `50f7e6aa9b6c5182331c9f6e1479623bb8222491` + `recipes-rtx.patch` (`sm_120a` v1.3, tree `4a951d01c2cf730e6fe43c57fbf313f2652281f6`, commit `ea2b841d`) or `recipes-spark.patch` (`sm_121a` v1.3.1, tree `c8cbeb37ae5b84096e177984e6cd2eb8996c0073`, commit `23bb1a2d`).

See [ENGINE_PIN.json](ENGINE_PIN.json) for all machine-readable digests and receipts.

This repository's code and configuration use [Apache-2.0](LICENSE). The upstream model and derived weights are subject to the [Tencent Hy License, Version 1.0](https://huggingface.co/tencent/Hy4.1-flash/blob/main/LICENSE), including Section 10 MaaS commercial terms. See [NOTICE](NOTICE) for third-party credits and [banner sources](assets/README.md) for the offline renderer.
