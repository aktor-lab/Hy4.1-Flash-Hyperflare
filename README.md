<div align="center">
  <img src="assets/preview-banner.png" alt="Hy4.1-Flash on Hyperflare with EXL3, by Lasse (@lasse_ai) and Niklas Lenz (@niklaslenz_ai)" width="100%" />
  <br /><br />
  <a href="https://aktorlab.com"><img src="https://img.shields.io/badge/Aktor_Lab-070D1A?style=for-the-badge" alt="Aktor Lab" /></a>
  <a href="https://huggingface.co/tencent/Hy4.1-flash"><img src="https://img.shields.io/badge/Tencent-Hy4.1--flash-0055E9?style=for-the-badge" alt="Tencent Hy4.1-flash" /></a>
  <a href="https://huggingface.co/aktor-lab/Hy4.1-Flash-EXL3-4.0bpw"><img src="https://img.shields.io/badge/EXL3-Staging-FF4D00?style=for-the-badge" alt="EXL3 staging" /></a>
  <a href="https://x.com/lasse_ai"><img src="https://img.shields.io/badge/@lasse__ai-F4F4F6?style=for-the-badge" alt="@lasse_ai" /></a>
  <a href="https://x.com/niklaslenz_ai"><img src="https://img.shields.io/badge/@niklaslenz__ai-F4F4F6?style=for-the-badge" alt="@niklaslenz_ai" /></a>
</div>

# Hy4.1-Flash EXL3 on Hyperflare

**Private staging** · Equal collaborators [Lasse (@lasse_ai)](https://x.com/lasse_ai) and [Niklas Lenz (@niklaslenz_ai)](https://x.com/niklaslenz_ai)

Serve [Tencent Hy4.1-flash](https://huggingface.co/tencent/Hy4.1-flash) on one RTX PRO 6000 Blackwell or DGX Spark GB10. Candidate B keeps the language backbone, DFly2.1 drafter and SigLIP2 vision encoder in **78.97 GiB**. The four BF16 Engram tables stream from NVMe, leaving room for FP8 MLA KV at up to **1,048,576 tokens**.

The installer builds directly from the two public upstream repositories ([NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference) and [local-inference-lab/hyperflare-blackwell-recipes](https://github.com/local-inference-lab/hyperflare-blackwell-recipes)) plus the verified SHA-256 and `git write-tree` pinned patches bundled under [patches/](patches/install-pins.json). [Engine metadata](ENGINE_PIN.json) records the exact public bases, patch digests, reconstructed tree hashes and RC1 qualification receipts for both GPUs.

> [!IMPORTANT]
> **Blackwell-Only & Local NVMe Check (run before downloading ~212 GB)**
>
> - **Blackwell-only GPU**: requires `sm_120` (RTX PRO 6000 Blackwell 96 GB, x86-64) or `sm_121` (DGX Spark GB10 121 GiB UMA, Arm64) with compute capability `>= 12.0` and CUDA Toolkit `13.0+`. Pre-Blackwell GPUs (`RTX 4090`, `3090`, `A100`, `H100`) and 16-32 GB consumer cards are unsupported. Run `./install.sh --check` FIRST so you do not waste a ~212 GB download.
> - **Local NVMe SSD required**: keep at least `220 GiB` free on a local NVMe SSD for the ~85 GB EXL3+DFly6 checkpoint from `aktor-lab/Hy4.1-Flash-EXL3-4.0bpw`, the ~127 GB (118.02 GiB) of four unmodified upstream BF16 SSD-Engram shards from `tencent/Hy4.1-flash`, the exported core and the disk prefix cache. **Do NOT place `--dir` or Engram shards on HDD or NAS/network mounts.**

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

| Profile | Memory | Default Reserve & KV | Launch |
| --- | --- | --- | --- |
| RTX PRO 6000 Blackwell · `sm_120a` | 96 GiB discrete | Uncapped · `--kv-cache-limit memory` | [start-rtx-pro-6000.sh](recipes/start-rtx-pro-6000.sh) |
| DGX Spark GB10 · `sm_121a` | 121 GiB UMA · Arm64 | `--memory-limit -10G` · `--kv-cache-limit auto` · `--embedding-table-cache-size 512M` | [start-dgx-spark-tp1.sh](recipes/start-dgx-spark-tp1.sh) |

### Out-of-the-box defaults (ON by default)

Both profiles ship ready for long-context agentic serving without extra tuning flags:

- **SigLIP2 vision**: enabled by default (never `--no-vision`).
- **Large shared FP8 KV pool**: RTX PRO 6000 defaults to `--kv-cache-limit memory` (`1,147,008` KV slots / `9.6 GiB`); DGX Spark defaults to `--kv-cache-limit auto --memory-limit -10G --embedding-table-cache-size 512M` (`1,211,520` M1 / `1,144,448` adaptive FP8 KV tokens). Both cover the exported native `1,048,576` context. Context length and adaptive DFly2.1 verification are embedded in the exported core (never pass `--context` or `--mtp-adaptive-verification` to `flare run`).
- **Local NVMe disk prefix caching**: enabled via `--prefix-cache-disk` (`<dir>/prefix_cache`) and `[paths] prefix_cache` in `export-config.toml` (pass `--prefix-cache-disk off` to disable, or `--prefix-cache-memory 16G` for an optional host-RAM warm tier on discrete-GPU hosts).
- **Adaptive DFly2.1 depth-3 drafting**: `dfly6` with `--speculative-method dfly21 --mtp-draft-tokens 3` and adaptive `confidence_head_with_lc`.
- **0 B VRAM SSD-Engram**: `--engram-storage disk` at export and `--embedding-table-storage disk` at serve stream the four BF16 Engram shards from local NVMe.
- **Wire-11 tool calling**: `HY_V4_ARGUMENT_TAGS` (`<tool_calls:opensource>`).
- **DGX Spark `-10G` unified-memory headroom**: applied automatically on `spark` (`--memory-limit -10G`) to qualify full 1M context while keeping peak process swap bounded.

See the [recipe flags](recipes/README.md) and [manual setup and verification guide](docs/MANUAL_INSTALL.md) for public base + patch reconstruction, alternate drafters and `aktor-verify`.

## Model architecture

Hy4.1-Flash has 220B total parameters, with 11.3B active for text plus 0.43B for vision. Its 155.5B language backbone combines one dense layer and 41 LatentMoE layers. Each MoE layer routes to 16 of 512 experts plus one shared expert. The backbone uses hidden size 3,072, a 120,832-token vocabulary and four iHC residual streams.

| Component | Configuration |
| --- | --- |
| Hybrid attention | 1:3 Sparse IndexPool (top-2048) and SWA-512 |
| N-gram Engram | 63.5B parameters, BF16 tables at layers 1, 11, 21 and 31 |
| Vision | SigLIP2-So400m-Patch16-Res512, 27 layers, hidden size 1,152 |
| Drafting | 0.85B DFly2.1, five layers, adaptive `confidence_head_with_lc` |

## Candidate B fidelity

The 4.0 bpw EXL3 MUL1 anchor plus four sparse overlays gives **4.1821 effective bpw**. KL measures divergence from the BF16 oracle. Lower is better.

| Evaluation | Anchor KL | Candidate B KL | Change |
| --- | ---: | ---: | ---: |
| Reused `heldout_240` · BF16 KV | 0.006661 | 0.005750 | -13.67% |
| Reused `heldout_240` · Q8 KV | 0.006647 | 0.005812 | -12.57% |
| Reused `vision_200` · BF16 ViT | 0.044244 | 0.018605 | -57.95% |
| Fresh `fresh_confirm_72` · ExLlamaV3 BF16 KV | 0.010416 | 0.009132 | -12.32% |
| Fresh `fresh_confirm_72` · ExLlamaV3 Q8 KV | 0.010418 | 0.009390 | -9.87% |
| Fresh `fresh_confirm_72` · Hyperflare FP8 KV (RTX core `00705d84`, 72 items) | No paired anchor | 0.009756 | 96.893% top-1 |
| Fresh `fresh_confirm_72` · Hyperflare FP8 KV (sensitivity, 70 items) | No paired anchor | 0.010183 | 96.812% top-1 |

On the frozen RTX RC1 core (`00705d84`), Hyperflare FP8 KV measured **0.009756 mean KL** (`96.893%` top-1) across all 72 items (`37,556` positions), and **0.010183 mean KL** (`96.812%` top-1) across 70 items (`35,419` positions) excluding two partial scored-span 24-gram overlaps with `heldout_240` (`fresh0027`, `fresh0042`; zero overlaps vs `calib_640` and zero ID or exact-hash overlaps vs `heldout_240`). On DGX Spark GB10 (`sm_121a`), greedy output IDs match `4,513/4,513` (`20/20` prompts) across arms, and verified Spark FP8 KV KL receipts (`job-142aef254b`, `fully_qualified`, full FP32 K8 `lm_head`, `0 B` Engram VRAM) measured **0.009953 mean KL** (`96.9752%` top-1, `36,420/37,556`) on `fresh_confirm_72`, **0.010386 mean KL** (`96.9056%` top-1, `34,323/35,419`) excluding the two partial `heldout_240` overlaps (`fresh0027`, `fresh0042`), and **0.004893 mean KL** (`98.0278%` top-1, `23,759/24,237`) on `locked20` (prior anchor KL is excluded and never reused). [Benchmarks](BENCHMARKS.md) covers the split audit, confidence intervals, per-domain throughput and engine comparison.

## Memory budget

| Component | Resident memory | Storage and context |
| --- | ---: | --- |
| Candidate B backbone | 77.456 GiB | EXL3 MUL1 |
| DFly2.1 | 0.640 GiB | EXL3 6.0 bpw |
| SigLIP2 | ~0.87 GiB | BF16 vision |
| **Full resident stack** | **78.97 GiB** | Before KV and runtime allocations |
| BF16 SSD-Engram | **0 B VRAM** | 118.02 GiB (~127 GB) across four shards on local NVMe |
| RTX PRO 6000 FP8 MLA KV | 9.6 GiB | `1,147,008` KV slots (`1,048,576` context), sampled VRAM `95,049 MiB` M1 / `95,089 MiB` d3 (`92.86 GiB`, `97,887 MiB` total), host VM HWM `5.841 GiB` |
| DGX Spark FP8 MLA KV | 9.85 GiB (M1) / 9.31 GiB (d3) | `1,211,520` (M1) / `1,144,448` (d3) KV tokens under `--memory-limit -10G`, sampled mem `112.07` / `111.46 GiB`, peak swap `1,058.84` / `1,771.68 MiB` |

### DGX Spark unified-memory headroom (`--memory-limit -10G`)

DGX Spark GB10 uses a single copy of the model in its 121 GiB unified memory pool, shared between the GPU, Linux OS and the page cache for the 127 GB NVMe SSD-Engram shards. `install.sh` automatically sets `--embedding-table-storage disk --embedding-table-cache-size 512M --kv-cache-limit auto --memory-limit -10G --mtp-draft-tokens 3` on `spark`. Explicit `-10G` headroom qualifies full `1,048,576` (1M) context (`1,211,520` M1 / `1,144,448` adaptive FP8 KV tokens) while keeping five-domain peak process swap bounded (`1,058.84 MiB` M1 / `1,771.68 MiB` adaptive d3). A tighter `-12G` diagnostic reserve yielded only `917,504` FP8 KV tokens (`< 1,048,576`). RTX PRO 6000 (96 GiB discrete VRAM) leaves `--memory-limit` uncapped by default.

## Agentic coding harnesses and tool calling

Hy4.1-Flash uses Helios wire-11 `HY_V4_ARGUMENT_TAGS` (`<tool_calls:opensource>`). Keep two request rules in mind when wiring agentic coding harnesses (OpenAI-compatible `/v1/chat/completions`):

1. **`reasoning_effort` and `max_tokens`**: the default `"high"` reasoning mode spends thinking tokens before emitting tool calls or final text. Use generous `max_tokens` (`>= 1024-2048`+) when `reasoning_effort` is `"high"` so thinking does not exhaust the budget before the tool call is emitted, or pass `"reasoning_effort": "no_think"` for fast low-budget (`256`-token) tool calls.
2. **OpenAI `strict: true` tool schemas**: when a tool sets `"strict": true`, every property in `parameters.properties` MUST be listed in `parameters.required` (use nullable types such as `["string", "null"]` for optional arguments, or set `"strict": false`). Omitting any property from `required` with `strict: true` returns HTTP 400.

See [docs/MANUAL_INSTALL.md](docs/MANUAL_INSTALL.md) for runnable `curl` examples covering both modes and strict vs non-strict tool schemas.

## Live performance

| Live Hyperflare metric | RTX PRO 6000 Blackwell | DGX Spark GB10 (TP1) |
| --- | --- | --- |
| Decode (tok/s) | 103.07 -> 128.02 tok/s (1.242x, DFly2.1 d3) | 11.43 -> 15.39 tok/s (1.346x, DFly2.1 d3) |
| Latency (ms/round) | 9.702 -> 14.277 ms/round | 87.471 -> 134.877 ms/round |
| Tau (tok/round) | 1.8278 (40/40 exact) | 2.0753 (20/20 prompts, 4,513/4,513 IDs exact) |
| Concurrency | 182.12 -> 185.20 tok/s (c=16 wall e2e, 67/67 exact) | 24.97 M1 / 23.91 d3 tok/s (B4 wall e2e; B2 14.47 / 14.13) |
| Prefill (tok/s) | 377.24 M1 vs 376.33 d3 tok/s (uncached / TTFT) | 53.1 M1 -> 53.8 d3 tok/s |

All RTX PRO 6000 gates passed on frozen core `00705d84` (static `5/5`, live `6/6`, structured `9/9`, prefix cache `0 -> 605/605`, exact parity `40/40` locked + `16/16` fresh + `67/67` concurrent). All DGX Spark gates passed on core `21a9daca` with ARM64 binary `57a10840` (static `5/5`, live `6/6`, structured `11/11`, `4,513/4,513` exact output IDs across `20/20` prompts, `B2` `2/2`, reordered `B2` `2/2`, `B4` `4/4`, prefix cache warm `3,372/3,396` vs `0` cold with `84.63x` adaptive / `84.82x` M1 TTFT speedup, and live `6/6` + live KV allocations `1,211,520` M1 / `1,144,448` adaptive as 1M context evidence). See [BENCHMARKS.md](BENCHMARKS.md) for full breakdowns and provenance.

## Engine and licensing

Both runtime and recipes reconstruct deterministically from public upstream commits plus the bundled verified patches in [patches/](patches/install-pins.json):

- [NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference) at `bdf5b56842e610a28c72d32d6b3b3f5afd42b9be` + `01-engine-hy-v4-parser.patch`, `02-engine-budget.patch`, `03-engine-lock.patch` -> tree `2a7319eae2fc1818620746647c99707cf517172d` (`8d91a136` equivalent + patch `e372f045`).
- [local-inference-lab/hyperflare-blackwell-recipes](https://github.com/local-inference-lab/hyperflare-blackwell-recipes) at `50f7e6aa9b6c5182331c9f6e1479623bb8222491` + `recipes-rtx.patch` (`sm_120a`, tree `6bc4c354af98c6bf2fc45f904bba04ec05d50b92`, commit `9850b49e`) or `recipes-spark.patch` (`sm_121a`, tree `7effe6562ee6c887ec80891920b1badbca58e3e8`, commit `ed42f484`).

See [ENGINE_PIN.json](ENGINE_PIN.json) for all machine-readable digests and receipts.

This repository's code and configuration use [Apache-2.0](LICENSE). The upstream model and derived weights are subject to the [Tencent Hy License, Version 1.0](https://huggingface.co/tencent/Hy4.1-flash/blob/main/LICENSE), including Section 10 MaaS commercial terms. See [NOTICE](NOTICE) for third-party credits and [banner sources](assets/README.md) for the offline renderer.
