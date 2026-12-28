# Hy4.1-Flash Candidate B qualification (v1.2)

**v1.2 Release** · Lasse (@lasse_ai) and Niklas Lenz (@niklaslenz_ai) · [Serving kit](README.md) · [Machine-readable results](ENGINE_PIN.json) · [RTX v1.2 receipt](receipts/rtx-pro-6000-v1.2-qualification.json)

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

## Fresh confirmation across engines (v1.2)

We froze Candidate B before scoring `fresh_confirm_72` (72 prompts across nine domains, `37,556` scored positions). A dense stride-1 disjointness audit confirmed zero scored-span 24-gram overlaps with `calib_640` and zero ID or exact-hash overlaps with `heldout_240`, while identifying two partial scored-span 24-gram overlaps with `heldout_240` (`fresh0027`, `fresh0042`). We report both the full 72-item result (`fresh72`) and the 70-item sensitivity result (`fresh70`) excluding those two items (`35,419` positions).

| Engine and KV | Split | Anchor KL | Candidate B KL | Delta vs v1.1 / RC1 / Anchor | Candidate B top-1 |
| --- | --- | ---: | ---: | ---: | ---: |
| ExLlamaV3 BF16 | `fresh_confirm_72` (72 items) | 0.010416 | 0.009132 | -12.32% vs anchor | 97.06% |
| ExLlamaV3 Q8 | `fresh_confirm_72` (72 items) | 0.010418 | 0.009390 | -9.87% vs anchor | 96.93% |
| Hyperflare BF16 | `fresh_confirm_72` (72 items) | No paired anchor | 0.009442 | +0.000052 vs EXL3 Q8 | 96.95% |
| Hyperflare FP8 (RTX PRO 6000 v1.2) | `fresh72` (72 items, 37,556 pos) | No paired anchor | 0.009719 | +0.000000 vs v1.1 / -0.000037 vs RC1 | 96.837% |
| Hyperflare FP8 (RTX PRO 6000 v1.2) | `fresh70` excl. `fresh0027`, `fresh0042` (70 items, 35,419 pos) | No paired anchor | 0.010137 | +0.000000 vs v1.1 / -0.000046 vs RC1 | 96.745% |
| Hyperflare FP8 (DGX Spark GB10 v1.1, core `a49415ae`) | `fresh72` (72 items, 37,556 pos) | No paired anchor | 0.009757 | -0.000195 vs RC1 (0.009953) | 97.002% |
| Hyperflare FP8 (DGX Spark GB10 v1.1, core `a49415ae`) | `fresh70` excl. `fresh0027`, `fresh0042` (70 items, 35,419 pos) | No paired anchor | 0.010188 | -0.000198 vs RC1 (0.010386) | 96.923% |

Paired bootstrap 95% CIs confirm non-regression on both platforms:
- **RTX PRO 6000 v1.2 (`kl_bf16`)**: `fresh72` `0.009719` (`36,368/37,556` top-1 = `96.837%`; delta vs v1.1 `+0.000000`, 95% CI `[-0.000004, +0.000004]`; delta vs RC1 `-0.000037`, 95% CI `[-0.000277, +0.000194]`); `fresh70` `0.010137` (`34,266/35,419` top-1 = `96.745%`; delta vs v1.1 `+0.000000`, 95% CI `[-0.000004, +0.000004]`; delta vs RC1 `-0.000046`, 95% CI `[-0.000293, +0.000200]`).
- **DGX Spark GB10 v1.1 (FP8 KV, `job-fbd7614a5a`)**: `fresh72` delta `-0.000195` (95% CI `[-0.000648, 0.000130]`, top-1 `97.002%` / `36,430/37,556` vs RC1 `96.975%`); `fresh70` delta `-0.000198` (95% CI `[-0.000660, 0.000150]`, top-1 `96.923%` / `34,329/35,419` vs RC1 `96.906%`). Prior anchor KL results are excluded and never reused.

## Memory and context

| Allocation | Size | Scope |
| --- | ---: | --- |
| Backbone | 77.456 GiB | Candidate B |
| DFly2.1 | 0.640 GiB | EXL3 6.0 bpw |
| Vision | ~0.87 GiB | BF16 SigLIP2 |
| **Resident stack** | **78.97 GiB** | Before KV, graph and runtime overhead |
| Engram on NVMe | 118.02 GiB (~127 GB) | Four BF16 shards, 0 B GPU VRAM (`disk` mode) |
| RTX PRO 6000 FP8 MLA KV | 9.5 GiB | `1,131,264` KV slots (`1,048,576` context), sampled VRAM peak `95,177.0 MiB` (`0.0 MiB` post-vision delta, `97,887 MiB` total) |
| DGX Spark FP8 MLA KV (`--memory-limit -10G`) | 21.6 GiB (M1) / 21.4 GiB (d3) | `2,672,512` (`2.67M`, M1) / `2,653,312` (`2.65M`, d3) FP8 KV tokens (`1,048,576` context), startup `12.9s` M1 / `12.4s` d3, sampled peak memory `111.90 GiB` M1 / `112.13 GiB` d3 (`0.0 MiB` post-vision delta) |

- **RTX PRO 6000 Blackwell** (`sm_120a`, 96 GiB GDDR7, TP1) fits the full stack, native `1,048,576`-token context, isolated disk prefix cache (`--prefix-cache-disk`) and shared KV pool. Verified v1.2 serve flags: `--gpus 0 --embedding-table-storage disk --kv-cache-limit memory --prefix-cache-disk ./.hy41-flash/prefix_cache --mtp-draft-tokens 3` (`0` for M1). VRAM peak (`95,177.0 MiB`, `0.0 MiB` post-vision delta) is sampled via `nvidia-smi`.
- **DGX Spark GB10** (`sm_121a`, Arm64, TP1, 121 GiB UMA) uses single-copy residency when `cudaDevAttrIntegrated != 0`. Verified v1.1 serve flags: `--gpus 0 --embedding-table-storage disk --embedding-table-cache-size 512M --memory-limit -10G --kv-cache-limit auto --mtp-draft-tokens 3` (`0` for M1; explicitly omits `--context` and `--mtp-adaptive-verification`, which come from the exported core). Under `--memory-limit -10G`, v1.1 allocates `2,672,512` (`2.67M`, `21.6 GiB`) FP8 KV tokens on M1 and `2,653,312` (`2.65M`, `21.4 GiB`) on d3 across 40 snapshot slots (`concurrency 8`).
- **DGX Spark swap & host paging disclosure**: DGX Spark v1.1 runs are not swap-free; live runs measured low process VmSwap peaks of `8.26 MiB` (d3) and `36.39 MiB` (M1), alongside host paging (`vmstat`) of `62,790` pages in / `10,349` pages out on d3 (`127,008` pages in / `0` pages out on M1).

## Live Hyperflare qualification (v1.2)

| Live Hyperflare metric | RTX PRO 6000 Blackwell (`sm_120a`, v1.2) | DGX Spark GB10 (`sm_121a`, TP1, v1.1) |
| --- | --- | --- |
| Decode (tok/s) | 113.82 -> 155.29 tok/s (1.364x, DFly2.1 d3, cap-256) | 23.245 -> 33.48 tok/s (1.440x, DFly2.1 d3, 5-domain) |
| Latency (ms/round) | 8.785 -> 13.515 ms/round | 43.020 -> 64.025 ms/round |
| Tau (tok/round) | 2.1020 (40/40 exact, 9,476/9,476 IDs) | 2.1436 (20/20 prompts, 4,588/4,588 IDs exact) |
| Concurrency | 258.44 -> 255.13 tok/s (cold c=16 wall E2E, 16/16 exact) | 73.88 M1 / 72.39 d3 tok/s (c=16 mixed 8-slot wall E2E; c=32 75.49 / 73.81) |
| Prefill (tok/s) | 4,180.49 M1 / 4,143.46 d3 tok/s (cold M=2048; 10k 2,210.66 / 2,223.40) | 524.86 M1 / 532.89 d3 tok/s (cold M=2048; 5-domain 466.47 / 448.64) |

### RTX PRO 6000 Blackwell (`sm_120a`, v1.2)

- **Provenance**: recipes commit `435502ea56abd1ce060826b04ee01e17d9963b1d` (tree `adc2cdb275ecbf1c7ffd86c5951e77330f0ca2ac`, reconstructed from public `50f7e6aa` + `patches/recipes-rtx.patch`, `hy41_fast_ops.cu` SHA-256 `778f0fd7c61db51ec3d3b16085ebc1153d3c561e5a0d6374af12535f8870a106`); unified core SHA-256 `656db0c9b8ce732bf5c4e858ac2220f9e56856b8902872082356154a9024e9d6`; engine tree `2a7319eae2fc1818620746647c99707cf517172d` (reconstructed from public `bdf5b568` + engine patches `01`, `02`, `03`; `8d91a136` equivalent + patch `e372f045`).
- **Greedy sampling payload**: `temperature=0, top_k=1, top_p=1, seed=0`. Default-sampling parity when `top_k` is omitted is NOT claimed.
- **BF16 MQA16 WAR fix & parity**: single-owner `sj == 0` `sm_m[sh]` load + `__shfl_sync` broadcast across SWA, indexed and split-K kernels. Isolated `compute-sanitizer` (`memcheck`, `racecheck`, `synccheck`) verification ran on `sm_121a` only (no RTX sanitizer claim). On RTX `sm_120a`, clean rebuild with fresh cache `.so` attestation verified `swa512_bf16` (`max_abs=0.000244`), `indexed_bf16` (`0.000488`) and `splitk4_bf16` (`0.000488`) vs TF32.
- **`fresh40_256` (cap-256) decode**: `40/40` M1/d3 exact (`9,476/9,476` completion token IDs).
  - M1: `113.82 tok/s` (`8.785 ms/round`, E2E `86.73 tok/s`; `1.063x` vs v1.1 `107.09`).
  - Adaptive DFly2.1 d3: `155.29 tok/s` (`13.515 ms/round`, `tau = 2.1020`, E2E `108.68 tok/s`; `1.364x` vs v1.2 M1, `1.105x` decode / `1.098x` E2E vs v1.1 `140.52 / 98.96`).
- **`disjoint30` (cap-128) decode**: `30/30` M1/d3 exact (`3,840/3,840` completion token IDs).
  - M1: `114.98 tok/s` (`8.697 ms/round`, E2E `111.95 tok/s`).
  - Adaptive DFly2.1 d3: `154.90 tok/s` (`12.633 ms/round`, `tau = 1.9569`, E2E `143.80 tok/s`).
- **Warm uncached prefill ladder (`512 / 2048 / 8192`, 3 repeats median, M1 / d3)**:
  - `M=512`: `2,579.00 / 2,593.27 tok/s` (`198.53 / 197.43 ms`)
  - `M=2048`: `4,167.45 / 4,146.31 tok/s` (`491.43 / 493.93 ms`)
  - `M=8192`: `3,862.02 / 3,844.32 tok/s` (`2,121.17 / 2,130.94 ms`)
- **Cold prefill ladder (`6/6` exact, M1 / d3 tok/s and speedup vs v1.1)**:
  - `M=64`: `753.32 / 742.26 tok/s` (`1.009x`)
  - `M=128`: `1,146.58 / 1,147.64 tok/s` (`0.999x`)
  - `M=256`: `1,801.40 / 1,793.61 tok/s` (`1.225x`)
  - `M=512`: `2,610.31 / 2,586.25 tok/s` (`1.273x`)
  - `M=1024`: `2,622.74 / 2,603.13 tok/s` (`1.012x`)
  - `M=2048`: `4,180.49 / 4,143.46 tok/s` (`489.89 / 494.27 ms`, `1.446x` M1 / `1.448x` d3 vs v1.1 `2,890.71 / 2,861.55`)
  - `10k` (`fresh40_256` long-10k): `2,210.66 / 2,223.40 tok/s` (`1.059x` M1 / `1.082x` d3 vs v1.1 `2,087.98 / 2,054.11`)
- **Matched COLD concurrency (wall E2E ONLY, M1 / d3 tok/s, ratio vs v1.1)**:
  - `c=1`: `102.06 / 108.91 tok/s` (`1/1` exact)
  - `c=4`: `203.95 / 204.76 tok/s` (`1.079x / 1.076x`, `4/4` exact)
  - `c=8`: `242.61 / 239.82 tok/s` (`1.051x / 1.046x`, `8/8` exact)
  - `c=16`: `258.44 / 255.13 tok/s` (`1.065x / 1.048x`, `16/16` exact)
  - `c=32`: `234.36 / 233.02 tok/s` (`1.083x / 1.081x`, `32/32` exact)
  - **Disclosure**: warm `c=16` and `c=32` speed ratios are explicitly excluded because prefix-cache reuse differed across arms/builds (`cache_matched_all4: false`).
- **Per-export gate coverage & runtime hashes**:
  - **Export A (unified `50f7e6aa` + `patches/recipes-rtx.patch`)**: core SHA-256 `656db0c9b8ce732bf5c4e858ac2220f9e56856b8902872082356154a9024e9d6`, fresh-cache `libhy41_fast_ops.so` `b98f90e7...`, `libhy41_exl3_moe.so` `62216dd4...`, `libmuse_glimmer_kernels.so` `7c57db34...`; covers full Tier 2 (`recipe_acceptance.py live 6/6`, `fresh40_256`, `disjoint30`, warm/cold prefill ladders, cold concurrency `c=1..32`, `fresh_confirm_72`/`fresh70` FP8 KV KL, and BF16 MQA16 parity).
  - **Export B (isolated T1+T3 + WAR fix)**: core SHA-256 `75f2c8b7645fa69cb9ceddccf75f14fc47ffe147626f6184c6f39aab34bd4104`, fresh-cache `libhy41_fast_ops.so` `ce37ed68...`, `libhy41_exl3_moe.so` `772b71c6...`, `libmuse_glimmer_kernels.so` `a088c1a4...`; covers clean `sm_120a` zero-spill build, fresh-cache re-export, live smoke, and `3/3` (`69/69` IDs) M1/d3 and cross-export greedy parity vs Export A.
- **Memory & acceptance gates**: sampled VRAM peak `95,177.0 MiB` (`0.0 MiB` post-vision delta); canonical static `5/5`, live `6/6`; full machine-readable receipt in [receipts/rtx-pro-6000-v1.2-qualification.json](receipts/rtx-pro-6000-v1.2-qualification.json).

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
