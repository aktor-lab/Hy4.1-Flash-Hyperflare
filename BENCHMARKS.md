# Hy4.1-Flash Candidate B qualification (v1.1)

**v1.1 Release** · Lasse (@lasse_ai) and Niklas Lenz (@niklaslenz_ai) · [Serving kit](README.md) · [Machine-readable results](ENGINE_PIN.json)

## What changed

The reference for each KL score is the BF16 oracle. The baseline for relative quant changes is the **4.0 bpw EXL3 MUL1 anchor**. We applied the following sparse overlays before scoring Candidate B at **4.1821 effective bpw**.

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
| --- | ---: | ---: | ---: | --- | --- | --- |
| BF16 | 0.006661 | 0.005750 | -13.67% | [-15.16%, -12.39%] | `p_holm < 0.0001` | 9/9 |
| Q8 | 0.006647 | 0.005812 | -12.57% | [-13.63%, -11.46%] | `p < 0.0001` | 9/9 |

BF16 KV improved on **196/240 prompts**. On the separate reused `vision_200` split (750 positions with the BF16 SigLIP2 ViT), anchor KL was **0.044244** and Candidate B KL was **0.018605**, a **-57.95%** change.

## Fresh confirmation across engines (v1.1)

We froze Candidate B before scoring `fresh_confirm_72` (72 prompts across nine domains, `37,556` scored positions). A dense stride-1 disjointness audit confirmed zero scored-span 24-gram overlaps with `calib_640` and zero ID or exact-hash overlaps with `heldout_240`, while identifying two partial scored-span 24-gram overlaps with `heldout_240` (`fresh0027`, `fresh0042`). We report both the full 72-item result (`fresh72`) and the 70-item sensitivity result (`fresh70`) excluding those two items (`35,419` positions).

| Engine and KV | Split | Anchor KL | Candidate B KL | Delta vs RC1 / Anchor | Candidate B top-1 |
| --- | --- | ---: | ---: | ---: | ---: |
| ExLlamaV3 BF16 | `fresh_confirm_72` (72 items) | 0.010416 | 0.009132 | -12.32% vs anchor | 97.06% |
| ExLlamaV3 Q8 | `fresh_confirm_72` (72 items) | 0.010418 | 0.009390 | -9.87% vs anchor | 96.93% |
| Hyperflare BF16 | `fresh_confirm_72` (72 items) | No paired anchor | 0.009442 | +0.000052 vs EXL3 Q8 | 96.95% |
| Hyperflare FP8 (RTX PRO 6000 v1.1) | `fresh72` (72 items, 37,556 pos) | No paired anchor | 0.009718 | -0.000038 vs RC1 (0.009756) | 96.837% |
| Hyperflare FP8 (RTX PRO 6000 v1.1) | `fresh70` excl. `fresh0027`, `fresh0042` (70 items, 35,419 pos) | No paired anchor | 0.010136 | -0.000046 vs RC1 (0.010183) | 96.745% |
| Hyperflare FP8 (DGX Spark GB10 v1.1, core `a49415ae`) | `fresh72` (72 items, 37,556 pos) | No paired anchor | 0.009757 | -0.000195 vs RC1 (0.009953) | 97.002% |
| Hyperflare FP8 (DGX Spark GB10 v1.1, core `a49415ae`) | `fresh70` excl. `fresh0027`, `fresh0042` (70 items, 35,419 pos) | No paired anchor | 0.010188 | -0.000198 vs RC1 (0.010386) | 96.923% |

Paired bootstrap 95% CIs vs RC1 confirm non-regression on both platforms:
- **RTX PRO 6000 v1.1 (`kl_bf16`)**: `fresh72` delta `-0.000038` (95% CI `[-0.000278, 0.000193]`, top-1 `96.837%` vs RC1 `96.893%`); `fresh70` delta `-0.000046` (95% CI `[-0.000295, 0.000201]`, top-1 `96.745%` vs RC1 `96.812%`).
- **DGX Spark GB10 v1.1 (FP8 KV, `job-fbd7614a5a`)**: `fresh72` delta `-0.000195` (95% CI `[-0.000648, 0.000130]`, top-1 `97.002%` / `36,430/37,556` vs RC1 `96.975%`); `fresh70` delta `-0.000198` (95% CI `[-0.000660, 0.000150]`, top-1 `96.923%` / `34,329/35,419` vs RC1 `96.906%`). Prior anchor KL results are excluded and never reused.

## Memory and context

| Allocation | Size | Scope |
| --- | ---: | --- |
| Backbone | 77.456 GiB | Candidate B |
| DFly2.1 | 0.640 GiB | EXL3 6.0 bpw |
| Vision | ~0.87 GiB | BF16 SigLIP2 |
| **Resident stack** | **78.97 GiB** | Before KV, graph and runtime overhead |
| Engram on NVMe | 118.02 GiB (~127 GB) | Four BF16 shards, 0 B GPU VRAM (`disk` mode) |
| RTX PRO 6000 FP8 MLA KV | 9.6 GiB | `1,147,008` KV slots (`1,048,576` context), sampled VRAM peak `95,261.0 MiB` (`0.0 MiB` post-vision delta, `97,887 MiB` total) |
| DGX Spark FP8 MLA KV (`--memory-limit -10G`) | 21.6 GiB (M1) / 21.4 GiB (d3) | `2,672,512` (`2.67M`, M1) / `2,653,312` (`2.65M`, d3) FP8 KV tokens (`1,048,576` context), startup `12.9s` M1 / `12.4s` d3, sampled peak memory `111.90 GiB` M1 / `112.13 GiB` d3 (`0.0 MiB` post-vision delta) |

- **RTX PRO 6000 Blackwell** (`sm_120a`, 96 GiB GDDR7, TP1) fits the full stack, native `1,048,576`-token context, isolated disk prefix cache (`--prefix-cache-disk`) and shared KV pool. Verified v1.1 serve flags: `--gpus 0 --embedding-table-storage disk --kv-cache-limit memory --prefix-cache-disk ./.hy41-flash/prefix_cache --mtp-draft-tokens 3` (`0` for M1). VRAM peak (`95,261.0 MiB`, `0.0 MiB` post-vision delta) is sampled via `nvidia-smi`.
- **DGX Spark GB10** (`sm_121a`, Arm64, TP1, 121 GiB UMA) uses single-copy residency when `cudaDevAttrIntegrated != 0`. Verified v1.1 serve flags: `--gpus 0 --embedding-table-storage disk --embedding-table-cache-size 512M --memory-limit -10G --kv-cache-limit auto --mtp-draft-tokens 3` (`0` for M1; explicitly omits `--context` and `--mtp-adaptive-verification`, which come from the exported core). Under `--memory-limit -10G`, v1.1 allocates `2,672,512` (`2.67M`, `21.6 GiB`) FP8 KV tokens on M1 and `2,653,312` (`2.65M`, `21.4 GiB`) on d3 across 40 snapshot slots (`concurrency 8`).
- **DGX Spark swap & host paging disclosure**: DGX Spark v1.1 runs are not swap-free; live runs measured low process VmSwap peaks of `8.26 MiB` (d3) and `36.39 MiB` (M1), alongside host paging (`vmstat`) of `62,790` pages in / `10,349` pages out on d3 (`127,008` pages in / `0` pages out on M1).

## Live Hyperflare qualification (v1.1)

| Live Hyperflare metric | RTX PRO 6000 Blackwell (`sm_120a`) | DGX Spark GB10 (`sm_121a`, TP1) |
| --- | --- | --- |
| Decode (tok/s) | 107.09 -> 140.52 tok/s (1.312x, DFly2.1 d3, cap-256) | 23.245 -> 33.48 tok/s (1.440x, DFly2.1 d3, 5-domain) |
| Latency (ms/round) | 9.338 -> 14.398 ms/round | 43.020 -> 64.025 ms/round |
| Tau (tok/round) | 2.0232 (40/40 exact, 9,476/9,476 IDs) | 2.1436 (20/20 prompts, 4,588/4,588 IDs exact) |
| Concurrency | 242.72 -> 243.33 tok/s (cold c=16 wall E2E, 16/16 exact) | 73.88 M1 / 72.39 d3 tok/s (c=16 mixed 8-slot wall E2E; c=32 75.49 / 73.81) |
| Prefill (tok/s) | 2,890.71 M1 / 2,861.55 d3 tok/s (cold M=2048; 10k 2,087.98 / 2,054.11) | 524.86 M1 / 532.89 d3 tok/s (cold M=2048; 5-domain 466.47 / 448.64) |

### RTX PRO 6000 Blackwell (`sm_120a`)

- **Provenance**: recipes commit `f2a78e53b273c41ce19cad5f4fd56cbecbf212d0` (tree `14486d2f7ca12f84cb12ab71682956ce4911d462`, reconstructed from public `50f7e6aa` + `patches/recipes-rtx.patch`); engine tree `2a7319eae2fc1818620746647c99707cf517172d` (reconstructed from public `bdf5b568` + engine patches `01`, `02`, `03`; `8d91a136` equivalent + patch `e372f045`).
- **Greedy sampling payload**: `temperature=0, top_k=1, top_p=1, seed=0`. Default-sampling parity when `top_k` is omitted is NOT claimed.
- **`fresh40_256` (cap-256) decode**: `40/40` M1/d3 exact (`9,476/9,476` completion token IDs).
  - M1: `107.09 tok/s` (`9.338 ms/round`, E2E `81.33 tok/s`).
  - Adaptive DFly2.1 d3: `140.52 tok/s` (`14.398 ms/round`, `tau = 2.0232`, E2E `98.96 tok/s`; `1.312x` vs v1.1 M1, `1.0523x` decode / `2.1629x` E2E vs RC1 d3).
  - Cross-build exact match vs RC1 M1: `4/40`.
- **`fresh40_128` (cap-128) decode**: `40/40` M1/d3 exact.
  - M1: `107.56 tok/s` (`9.297 ms/round`).
  - Adaptive DFly2.1 d3: `141.37 tok/s` (`13.896 ms/round`, `tau = 1.9644`, E2E `29.63 -> 79.74 tok/s`, `2.69x` vs RC1 d3).
  - Cross-build exact match vs RC1 M1: `7/40`.
- **Cold prefill ladder (`6/6` exact, M1 / d3 tok/s and speedup vs RC1)**:
  - `M=64`: `746.61 / 745.72 tok/s` (`1.71x`)
  - `M=128`: `1,147.40 / 1,134.15 tok/s` (`3.68x`)
  - `M=256`: `1,471.03 / 1,466.67 tok/s` (`3.47x`)
  - `M=512`: `2,051.01 / 2,047.15 tok/s` (`4.71x`)
  - `M=1024`: `2,591.21 / 2,562.94 tok/s` (`9.42x`)
  - `M=2048`: `2,890.71 / 2,861.55 tok/s` (`6.97x`)
  - `10k` (`fresh40_128` long-10k): `2,087.98 / 2,054.11 tok/s` (`5.29x` M1 vs RC1 `395.01`)
- **Matched COLD concurrency (wall E2E ONLY, M1 / d3 tok/s, ratio vs RC1)**:
  - `c=1`: `96.73 / 92.73 tok/s` (`1/1` exact)
  - `c=4`: `189.07 / 190.29 tok/s` (`1.43x / 1.40x`, `4/4` exact)
  - `c=8`: `230.87 / 229.37 tok/s` (`1.56x / 1.55x`, `8/8` exact)
  - `c=16`: `242.72 / 243.33 tok/s` (`1.89x / 1.88x`, `16/16` exact)
  - `c=32`: `216.43 / 215.51 tok/s` (`2.54x / 2.52x`, `32/32` exact)
  - **Disclosure**: warm `c=16` and `c=32` speed ratios vs RC1 are explicitly excluded because prefix-cache reuse differed across arms/builds (`cache_matched_all4: false`).
- **Memory & acceptance gates**: sampled VRAM peak `95,261.0 MiB` (`0.0 MiB` post-vision delta); canonical static `5/5`, live `6/6`; long system cache (`8,225` reused tokens, `3,271.84 -> 86.46 ms` M1 / `3,345.47 -> 86.14 ms` d3), split prefill (`6,041` tokens), reordered `c=4` and preserved `fresh_0037` (`M=64`, `M=128`) all exact.

### DGX Spark GB10 (`sm_121a`, Arm64, core `a49415ae`)

- **Provenance**: recipes commit `dae2fe11ec144663f991bbe43a49c107b93abfbd` (tree `1826b661e243d1c8942cb8bb0d8c0746b8c49a62`, reconstructed from public `50f7e6aa` + `patches/recipes-spark.patch`); core ID `a49415ae483218fcef2ceb59186b781cbea22d461e22f4d0c972d80df99be7fd` (`a49415ae`), ARM64 binary SHA-256 `57a108401fcc7cc72777c1610e9da2e54fe28b216028bf0ea264883565176b8b` (`57a10840`); engine tree `2a7319eae2fc1818620746647c99707cf517172d` (`8d91a136` equivalent + patch `e372f045`).
- **Greedy sampling payload**: `temperature=0, top_k=1, top_p=1, seed=42`. Default-sampling parity when `top_k` is omitted is NOT claimed.
- **`five_domain` decode (`c=1`, `20/20` finishes, `4,588/4,588` exact output tokens)**:
  - M1: `23.245 tok/s` (`43.020 ms/round`, `2.03x` vs RC1 `11.432`, 5-domain prefill `466.47 tok/s`).
  - Adaptive DFly2.1 d3: `33.48 tok/s` (`64.025 ms/round`, `tau = 2.1436`, accept rate `56.29%`, `1.440x` vs v1.1 M1, `2.18x` vs RC1 `15.387`, 5-domain prefill `448.64 tok/s`).
  - Matched 5-domain prefill speedup vs RC1: `8.79x` M1 / `8.33x` d3 (`466.47 / 448.64` vs RC1 `53.08 / 53.84 tok/s`).
  - Per-domain DFly2.1 d3 decode: `chat` `27.672`, `code` `41.595`, `long_context` `25.026`, `reasoning` `40.50`, `tools` `42.951` tok/s.
  - Cross-build exact match vs RC1 M1: `1/20`.
- **Cold prefill ladder (`12/12` exact trials, M1 / d3 tok/s by TTFT)**:
  - `M=64`: `245.36 / 250.68 tok/s`
  - `M=128`: `245.15 / 244.68 tok/s`
  - `M=256`: `506.91 / 493.96 tok/s`
  - `M=512`: `609.42 / 482.11 tok/s`
  - `M=1024`: `568.21 / 366.84 tok/s`
  - `M=2048`: `524.86 / 532.89 tok/s`
- **Mixed-cache 8-slot concurrency (wall E2E, `61/61` exact rows, M1 / d3 tok/s)**:
  - `c=1`: `22.09 / 27.95 tok/s` (`1/1` exact)
  - `c=4`: `51.83 / 51.29 tok/s` (`4/4` exact)
  - `c=8`: `71.42 / 67.35 tok/s` (`8/8` exact)
  - `c=16`: `73.88 / 72.39 tok/s` (`16/16` exact)
  - `c=32`: `75.49 / 73.81 tok/s` (`32/32` exact)
  - Reordered `B2`: exact on both M1 and d3.
- **Live FP8 KV, memory & swap (`--memory-limit -10G`)**:
  - Live FP8 KV: `2,672,512` (`2.67M`, `21.6 GiB`) M1 / `2,653,312` (`2.65M`, `21.4 GiB`) d3; startup `12.9s` M1 / `12.4s` d3.
  - Sampled peak memory: `111.90 GiB` M1 / `112.13 GiB` d3 (`0.0 MiB` post-vision delta).
  - Swap & host paging (not swap-free): process VmSwap peak `8.26 MiB` (d3) / `36.39 MiB` (M1); host paging `62,790` pages in / `10,349` pages out on d3 (`127,008` in / `0` out on M1).
- **Acceptance gates**: canonical static `5/5`, live `6/6` (M1 and d3), structured `11/11` (M1 and d3).
- **Diagnostic disclosures**:
  - **Earlier Spark 48-vs-40 snapshot eviction miss**: both RC1 and v1.1 allocate `40` shared snapshot slots; the earlier `3,396`-token prefix miss occurred after `48` snapshots from the 20-prompt 5-domain run competed for those `40` slots (fresh starts hit `3,372/3,396` tokens and long-cache hit `5,184` tokens).
  - **TF32 `18-ULP` diagnostic**: `stage3_tf32_worst_outlier_swa_s64_p0` (coord `[1, 41, 149]`, cand `0.00138092` vs ref `0.00151599`, abs err `0.00013507`, `18 ULP`) fails under the original `1-ULP` criterion; the 3-way FP32 audit and all live/KL gates passed.
  - **KL (`job-fbd7614a5a`, FP8 KV)**: `fresh72` `0.009757` (`97.002%` top-1, `37,556` pos), `fresh70` sensitivity excl. `fresh0027`, `fresh0042` `0.010188` (`96.923%` top-1, `35,419` pos).
