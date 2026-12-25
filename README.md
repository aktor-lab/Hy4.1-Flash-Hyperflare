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

The checkpoint, recipe branch and runtime commit require staging access. Final public pins and live performance are pending. [Engine metadata](ENGINE_PIN.json) records exactly which versions and results this kit describes.

## Quick Start

From this checkout, preview either profile on a CPU-only machine.

```bash
./install.sh --dry-run --gpu pro6000
./install.sh --dry-run --gpu spark
```

On the target host, use Linux with CUDA Toolkit 13.0+, Git, Python 3, `uv` with Python 3.12, Rust `cargo`, the `hf` CLI and at least 220 GiB free on NVMe. Allow extra space for the build and core cache. With access to the staging artifacts, run the preflight and installer.

```bash
./install.sh --check
./install.sh
```

The installer checks the GPU, builds the staged engine, downloads [Candidate B](https://huggingface.co/aktor-lab/Hy4.1-Flash-EXL3-4.0bpw), exports the core and starts an OpenAI-compatible endpoint at `http://127.0.0.1:8000/v1`. Use `--dir` to select the NVMe workspace or `--export-only` to stop before serving. It leaves drivers and CUDA untouched.

| Profile | Memory | Launch |
| --- | --- | --- |
| RTX PRO 6000 Blackwell · `sm_120a` | 96 GiB discrete | [start-rtx-pro-6000.sh](recipes/start-rtx-pro-6000.sh) |
| DGX Spark GB10 · `sm_121a` | 121 GiB UMA · Arm64 | [start-dgx-spark-tp1.sh](recipes/start-dgx-spark-tp1.sh) |

Both profiles enable vision, adaptive depth-3 DFly2.1, disk Engram and Helios wire-11 tool calls. See the [recipe flags](recipes/README.md) and [manual setup and verification guide](docs/MANUAL_INSTALL.md) for pin checks, alternate drafters and `aktor-verify`.

## Model architecture

Hy4.1-Flash has 220B total parameters, with 11.3B active for text plus 0.43B for vision. Its 155.5B language backbone combines one dense layer and 41 LatentMoE layers. Each MoE layer routes to 16 of 512 experts plus one shared expert. The backbone uses hidden size 3,072, a 120,832-token vocabulary and four iHC residual streams.

| Component | Configuration |
| --- | --- |
| Hybrid attention | 1:3 Sparse IndexPool (top-2048) and SWA-512 |
| N-gram Engram | 63.5B parameters, BF16 tables at layers 1, 11, 21 and 31 |
| Vision | SigLIP2-So400m-Patch16-Res512, 27 layers, hidden size 1,152 |
| Drafting | 0.85B DFly2.1, five layers, adaptive `confidence_head_with_lc` |

## Candidate B fidelity

The 4.0 bpw EXL3 MUL1 anchor plus four sparse overlays gives **4.1821 effective bpw**. KL measures divergence from the BF16 oracle. Lower is better. The banner's **-13.67%** is the relative reduction from the anchor on reused text with BF16 KV. Its **0.0097** is a separate, rounded Hyperflare result on fresh text with FP8 KV.

| Evaluation | Anchor KL | Candidate B KL | Change |
| --- | ---: | ---: | ---: |
| Reused `heldout_240` · BF16 KV | 0.006661 | 0.005750 | -13.67% |
| Reused `heldout_240` · Q8 KV | 0.006647 | 0.005812 | -12.57% |
| Reused `vision_200` · BF16 ViT | 0.044244 | 0.018605 | -57.95% |
| Fresh `fresh_confirm_72` · ExLlamaV3 BF16 KV | 0.010416 | 0.009132 | -12.32% |
| Fresh `fresh_confirm_72` · ExLlamaV3 Q8 KV | 0.010418 | 0.009390 | -9.87% |

On the same 37,556 fresh positions Hyperflare measured **0.009726 KL** with FP8 KV (96.93% top-1 agreement) and **0.009442 KL** with BF16 KV (96.95%). [Benchmarks](BENCHMARKS.md) covers the split audit, confidence intervals and engine comparison.

## Memory budget

| Component | Resident memory | Storage and context |
| --- | ---: | --- |
| Candidate B backbone | 77.456 GiB | EXL3 MUL1 |
| DFly2.1 | 0.640 GiB | EXL3 6.0 bpw |
| SigLIP2 | ~0.87 GiB | BF16 vision |
| **Full resident stack** | **78.97 GiB** | Before KV and runtime allocations |
| BF16 SSD-Engram | **0 B VRAM** | 118.02 GiB (~127 GB) across four shards |
| RTX FP8 MLA KV | ~9.2-9.5 GiB | 1M native cap, shared KV and prefix cache |

Spark uses a single copy in unified memory. Reserve headroom with `--memory-limit` when the OS and Engram page cache compete for space.

## Live performance

| Live Hyperflare metric | RTX PRO 6000 Blackwell | DGX Spark GB10 (TP1) |
| --- | --- | --- |
| Decode (tok/s) | [PENDING FINAL QUALIFICATION RECEIPTS] | [PENDING FINAL QUALIFICATION RECEIPTS] |
| Latency (ms/round) | [PENDING FINAL QUALIFICATION RECEIPTS] | [PENDING FINAL QUALIFICATION RECEIPTS] |
| Tau (tok/round) | [PENDING FINAL QUALIFICATION RECEIPTS] | [PENDING FINAL QUALIFICATION RECEIPTS] |
| Concurrency | [PENDING FINAL QUALIFICATION RECEIPTS] | [PENDING FINAL QUALIFICATION RECEIPTS] |
| Prefill (tok/s) | [PENDING FINAL QUALIFICATION RECEIPTS] | [PENDING FINAL QUALIFICATION RECEIPTS] |

## Engine and licensing

The [private recipe branch](https://github.com/aktor-lab/hyperflare-recipes/tree/feat/hy41-flash-exl3) descends from `01dd5807`. [NVIDIA Hyperflare](https://github.com/NVIDIA/hyperflare-inference) uses staging revision `8d91a136`. See [ENGINE_PIN.json](ENGINE_PIN.json) for the public release fields.

This repository's code and configuration use [Apache-2.0](LICENSE). The upstream model and derived weights are subject to the [Tencent Hy License, Version 1.0](https://huggingface.co/tencent/Hy4.1-flash/blob/main/LICENSE), including Section 10 MaaS commercial terms. See [NOTICE](NOTICE) for third-party credits and [banner sources](assets/README.md) for the offline renderer.
