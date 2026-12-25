# Hy4.1-Flash Candidate B qualification

**Private staging** · Lasse (@lasse_ai) and Niklas Lenz (@niklaslenz_ai) · [Serving kit](README.md) · [Machine-readable results](ENGINE_PIN.json)

## What changed

The reference for each KL score is the BF16 oracle. The baseline for relative changes is the **4.0 bpw EXL3 MUL1 anchor**. We applied the following sparse overlays before scoring Candidate B at **4.1821 effective bpw**.

| Overlay | K | Tensors |
| --- | ---: | --- |
| `ov_head_l00` | 8 | `lm_head` and layer 0 dense MLP |
| `ov_routed_latent8` | 8 | Routed latent projections in all 41 MoE layers |
| `ov_downproj_top6_5bpw` | 5 | Expert `down_proj` in layers 19, 30, 35, 36, 37, 41 |
| `ov_downproj_next6_5bpw` | 5 | Expert `down_proj` in layers 26, 29, 31, 34, 39, 40 |

KL is token-weighted. Percentage change uses the unrounded scores. Top-1 is agreement with the oracle at scored positions.

## Reused evaluation data

The `heldout_240` split contains 219,128 scored positions across nine domains. The same split was used during refinement. The independent test below measures generalization.

| KV | Anchor KL | Candidate B KL | Change | Cluster 95% CI for change | Significance | Domains improved |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| BF16 | 0.006661 | 0.005750 | -13.67% | [-15.16%, -12.39%] | `p_holm < 0.0001` | 9/9 |
| Q8 | 0.006647 | 0.005812 | -12.57% | [-13.63%, -11.46%] | `p < 0.0001` | 9/9 |

BF16 KV improved on **196/240 prompts**. On the separate reused `vision_200` split (750 positions with the BF16 SigLIP2 ViT), anchor KL was **0.044244** and Candidate B KL was **0.018605**, a **-57.95%** change.

## Fresh confirmation across engines

We froze Candidate B before scoring `fresh_confirm_72`. The 72 prompts cover nine domains and 37,556 scored positions. The audit found **zero overlap** with `calib_640` and `heldout_240` by source row, normalized hash or 24-gram.

| Engine and KV | Anchor KL | Candidate B KL | Change vs anchor | Candidate B top-1 |
| --- | ---: | ---: | ---: | ---: |
| ExLlamaV3 BF16 | 0.010416 | 0.009132 | -12.32% | 97.06% |
| ExLlamaV3 Q8 | 0.010418 | 0.009390 | -9.87% | 96.93% |
| Hyperflare FP8 | No paired anchor | 0.009726 | N/A | 96.93% |
| Hyperflare BF16 | No paired anchor | 0.009442 | N/A | 96.95% |

Hyperflare BF16 KV is **0.000052 KL** above ExLlamaV3 Q8 KV. The reused BF16 improvement and this fresh result come from different splits.

## Memory and context

| Allocation | Size | Scope |
| --- | ---: | --- |
| Backbone | 77.456 GiB | Candidate B |
| DFly2.1 | 0.640 GiB | EXL3 6.0 bpw |
| Vision | ~0.87 GiB | BF16 SigLIP2 |
| **Resident stack** | **78.97 GiB** | Before KV, graph and runtime overhead |
| Engram on NVMe | 118.02 GiB (~127 GB) | Four BF16 shards, 0 B GPU VRAM |
| RTX PRO 6000 FP8 MLA KV | ~9.2-9.5 GiB | 1,141,120 tokens allocated in the measured pool |

- **RTX PRO 6000 Blackwell** (`sm_120a`, 96 GiB) fits the full stack, native 1,048,576-token context, disk prefix cache and shared KV pool. The measured pool allocation exceeds the per-sequence ceiling. The launcher defaults to `--kv-cache-limit memory` to fill available GPU memory for the shared FP8 KV pool.
- **DGX Spark GB10** (`sm_121a`, Arm64, TP1, 121 GiB UMA) uses single-copy residency when `cudaDevAttrIntegrated != 0`. The model supports up to 1M context with FP8 MLA KV. The launcher defaults to `--memory-limit -16G` (recommended `10-16 GiB` reserve) to leave room for OS memory and file-backed Engram pages and prevent host swap thrash. A tighter `--memory-limit` can reduce available context.

## Live Hyperflare qualification

| Live Hyperflare metric | RTX PRO 6000 Blackwell | DGX Spark GB10 (TP1) |
| --- | --- | --- |
| Decode (tok/s) | [PENDING FINAL QUALIFICATION RECEIPTS] | [PENDING FINAL QUALIFICATION RECEIPTS] |
| Latency (ms/round) | [PENDING FINAL QUALIFICATION RECEIPTS] | [PENDING FINAL QUALIFICATION RECEIPTS] |
| Tau (tok/round) | [PENDING FINAL QUALIFICATION RECEIPTS] | [PENDING FINAL QUALIFICATION RECEIPTS] |
| Concurrency | [PENDING FINAL QUALIFICATION RECEIPTS] | [PENDING FINAL QUALIFICATION RECEIPTS] |
| Prefill (tok/s) | [PENDING FINAL QUALIFICATION RECEIPTS] | [PENDING FINAL QUALIFICATION RECEIPTS] |

For the release comparison use the locked five-domain suite on both hosts. Record the engine and recipe commits, device, memory limit, context, KV dtype, drafter, clocks, power limits and concurrency alongside each receipt. Report tau as accepted tokens per round including the guaranteed bonus token. Keep prefill results separate from decode. Replace pending cells only after the final run is verified.
