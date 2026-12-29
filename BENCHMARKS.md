# Hy4.1-Flash Candidate B qualification (v1.3.1)

**v1.3.1 Release** · Lasse (@lasse_ai) and Niklas Lenz (@niklaslenz_ai) · [Serving kit](README.md) · [Machine-readable results](ENGINE_PIN.json) · [RTX v1.3 receipt](receipts/rtx-pro-6000-v1.3-qualification.json) · [Spark v1.3.1 receipt](receipts/dgx-spark-v1.3.1-qualification.json) · [Spark v1.3 archive](receipts/dgx-spark-v1.3-qualification.json) · [RTX v1.2 archive](receipts/rtx-pro-6000-v1.2-qualification.json)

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

## Fresh confirmation across engines (v1.3.1)

We froze Candidate B before scoring `fresh_confirm_72` (72 prompts across nine domains, `37,556` scored positions). A dense stride-1 disjointness audit confirmed zero scored-span 24-gram overlaps with `calib_640` and zero ID or exact-hash overlaps with `heldout_240`, while identifying two partial scored-span 24-gram overlaps with `heldout_240` (`fresh0027`, `fresh0042`). We report both the full 72-item result (`fresh72`) and the 70-item sensitivity result (`fresh70`) excluding those two items (`35,419` positions).

| Engine and KV | Split | Anchor KL | Candidate B KL | Delta vs v1.2 / v1.1 / RC1 / Anchor | Candidate B top-1 |
| --- | --- | ---: | ---: | ---: | ---: |
| ExLlamaV3 BF16 | `fresh_confirm_72` (72 items) | 0.010416 | 0.009132 | -12.32% vs anchor | 97.06% |
| ExLlamaV3 Q8 | `fresh_confirm_72` (72 items) | 0.010418 | 0.009390 | -9.87% vs anchor | 96.93% |
| Hyperflare BF16 | `fresh_confirm_72` (72 items) | No paired anchor | 0.009442 | +0.000052 vs EXL3 Q8 | 96.95% |
| Hyperflare FP8 (RTX PRO 6000 v1.3, `ea2b841d`) | `fresh72` (72 items, 37,556 pos) | No paired anchor | 0.009742 | +0.000023 vs v1.2 / -0.000014 vs RC1 | 96.879% |
| Hyperflare FP8 (RTX PRO 6000 v1.3, `ea2b841d`) | `fresh70` excl. `fresh0027`, `fresh0042` (70 items, 35,419 pos) | No paired anchor | 0.010170 | +0.000033 vs v1.2 / -0.000013 vs RC1 | 96.807% |
| Hyperflare FP8 (RTX PRO 6000 v1.2 ref) | `fresh72` (72 items, 37,556 pos) | No paired anchor | 0.009719 | +0.000000 vs v1.1 / -0.000037 vs RC1 | 96.837% |
| Hyperflare FP8 (RTX PRO 6000 v1.2 ref) | `fresh70` excl. `fresh0027`, `fresh0042` (70 items, 35,419 pos) | No paired anchor | 0.010137 | +0.000000 vs v1.1 / -0.000046 vs RC1 | 96.745% |
| Hyperflare FP8 (DGX Spark GB10 v1.3.1, `23bb1a2d`) | `fresh72` (72 items, 37,556 pos) | No paired anchor | 0.009882 | +0.000125 vs v1.1 / -0.000071 vs RC1 | 96.770% |
| Hyperflare FP8 (DGX Spark GB10 v1.3.1, `23bb1a2d`) | `fresh70` excl. `fresh0027`, `fresh0042` (70 items, 35,419 pos) | No paired anchor | 0.010303 | +0.000115 vs v1.1 / -0.000082 vs RC1 | 96.685% |
| Hyperflare FP8 (DGX Spark GB10 v1.3 ref, `718bce80`) | `fresh72` (72 items, 37,556 pos) | No paired anchor | 0.009862 | +0.000105 vs v1.1 / -0.000090 vs RC1 | 96.903% |
| Hyperflare FP8 (DGX Spark GB10 v1.3 ref, `718bce80`) | `fresh70` excl. `fresh0027`, `fresh0042` (70 items, 35,419 pos) | No paired anchor | 0.010272 | +0.000084 vs v1.1 / -0.000113 vs RC1 | 96.827% |
| Hyperflare FP8 (DGX Spark GB10 v1.1 ref, core `a49415ae`) | `fresh72` (72 items, 37,556 pos) | No paired anchor | 0.009757 | -0.000195 vs RC1 (0.009953) | 97.002% |
| Hyperflare FP8 (DGX Spark GB10 v1.1 ref, core `a49415ae`) | `fresh70` excl. `fresh0027`, `fresh0042` (70 items, 35,419 pos) | No paired anchor | 0.010188 | -0.000198 vs RC1 (0.010386) | 96.923% |

Paired bootstrap 95% CIs confirm non-regression on both platforms:
- **RTX PRO 6000 v1.3 (`ea2b841d`, FP8 KV)**: `fresh72` `0.009742` (`36,384/37,556` top-1 = `96.879%`; delta vs v1.2 `0.009719` `+0.000023`, 95% CI `[-0.000200, +0.000231]`; delta vs RC1 `-0.000014`, 95% CI `[-0.000274, +0.000201]`); `fresh70` `0.010170` (`34,288/35,419` top-1 = `96.807%`; delta vs v1.2 `0.010137` `+0.000033`, 95% CI `[-0.000203, +0.000257]`; delta vs RC1 `-0.000013`, 95% CI `[-0.000281, +0.000220]`). Zero NaN/Inf.
- **RTX PRO 6000 v1.2 ref (`kl_bf16`)**: `fresh72` `0.009719` (`36,368/37,556` top-1 = `96.837%`; delta vs v1.1 `+0.000000`, 95% CI `[-0.000004, +0.000004]`); `fresh70` `0.010137` (`34,266/35,419` top-1 = `96.745%`).
- **DGX Spark GB10 v1.3.1 (`23bb1a2d`, core `ed2db8f6`, FP8 KV)**: `fresh72` `0.009882` (`96.770%` top-1, `+0.000125` vs v1.1, `-0.000071` vs RC1, `0` NaN/Inf); `fresh70` `0.010303` (`96.685%` top-1, `+0.000115` vs v1.1, `-0.000082` vs RC1).
- **DGX Spark GB10 v1.3 ref (`718bce80`, core `c6d49682`, FP8 KV)**: `fresh72` `0.009862` (`96.903%` top-1); `fresh70` `0.010272` (`96.827%` top-1).
- **DGX Spark GB10 v1.1 ref (FP8 KV)**: `fresh72` `0.009757` (`97.002%` top-1, `36,430/37,556`, delta vs RC1 `-0.000195`, 95% CI `[-0.000648, 0.000130]`); `fresh70` `0.010188` (`96.923%` top-1, `34,329/35,419`, delta vs RC1 `-0.000198`, 95% CI `[-0.000660, 0.000150]`). Prior anchor KL results are excluded and never reused.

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

- **RTX PRO 6000 Blackwell** (`sm_120a`, 96 GiB GDDR7, TP1) fits the full stack, native `1,048,576`-token context, isolated disk prefix cache (`--prefix-cache-disk`) and shared KV pool. Verified serve flags: `--gpus 0 --embedding-table-storage disk --kv-cache-limit memory --prefix-cache-disk ./.hy41-flash/prefix_cache --mtp-draft-tokens 3` (`0` for M1). VRAM peak (`95,177.0 MiB`, `0.0 MiB` post-vision delta) is sampled via `nvidia-smi`.
- **DGX Spark GB10** (`sm_121a`, Arm64, TP1, 121 GiB UMA) uses single-copy residency when `cudaDevAttrIntegrated != 0`. Verified serve flags: `--gpus 0 --embedding-table-storage disk --embedding-table-cache-size 512M --memory-limit -10G --kv-cache-limit auto --mtp-draft-tokens 3` (`0` for M1; explicitly omits `--context` and `--mtp-adaptive-verification`, which come from the exported core). Under `--memory-limit -10G`, v1.1 allocates `2,672,512` (`2.67M`, `21.6 GiB`) FP8 KV tokens on M1 and `2,653,312` (`2.65M`, `21.4 GiB`) on d3 across 40 snapshot slots (`concurrency 8`). v1.3 reduces fixed core device memory by `424.32 MiB` (`88,334,139,392` vs `88,779,071,488` bytes) with `112.218 GiB` M1 / `112.183 GiB` d3 peak memory, `0.0 MiB` VmSwap, and `0` host swap-out pages.
- **DGX Spark swap & host paging disclosure**: historical DGX Spark v1.1 runs are not swap-free; v1.1 measured low process VmSwap peaks of `8.26 MiB` (d3) and `36.39 MiB` (M1), alongside host paging (`vmstat`) of `62,790` pages in / `10,349` pages out on d3 (`127,008` pages in / `0` pages out on M1).

## Live Hyperflare qualification (v1.3.1)

| Live Hyperflare metric | RTX PRO 6000 Blackwell (`sm_120a`, v1.3) | DGX Spark GB10 (`sm_121a`, TP1, v1.3.1) |
| --- | --- | --- |
| Decode (tok/s) | 122.55 -> 160.10 tok/s (1.306x, DFly2.1 d3, cap-256) | 23.245 -> 33.48 tok/s v1.1 ref (v1.3.1 paired: +2.2% M1, +1.5% d3) |
| Latency (ms/round) | 8.160 -> 12.830 ms/round | 43.020 -> 64.025 ms/round v1.1 ref (v1.3.1 paired: -2.1% M1, -1.6% d3) |
| Tau (tok/round) | 2.0572 (40/40 exact, 9,390/9,390 IDs) | 2.1436 v1.1 ref (v1.3.1: 20/20 exact, 61/61 conc, 22.85x d3 cache) |
| Concurrency | 288.09 -> 288.16 tok/s (cold c=16 wall E2E, 16/16 exact) | 73.88 M1 / 72.39 d3 tok/s v1.1 ref (v1.3.1 paired: +3.6%/+5.5% c=16) |
| Prefill (tok/s) | 5,979.34 M1 / 5,862.31 d3 tok/s (cold M=2048; 10k 2,814.1 / 2,795.0) | 524.86 M1 / 532.89 d3 tok/s v1.1 ref (v1.3.1: 2.07x M512, 1.70x M2048) |

### RTX PRO 6000 Blackwell (`sm_120a`, v1.3)

- **Provenance**: recipes commit `ea2b841d3071dff94b12c6b4e96a430f7b6323b7` (tree `4a951d01c2cf730e6fe43c57fbf313f2652281f6`, reconstructed from public `50f7e6aa` + `patches/recipes-rtx.patch` SHA-256 `eb2060d78594c1b20ca95a00a5802614710f53b2f3db6bdfef3011e56299f90b`, `hy41_fast_ops.cu` SHA-256 `f25c6ad4ac1e128057e70566918b3b0783376da447acb550f6cda1a2a89f632a`); Export A unified core SHA-256 `c88c09591e003b6e20f5475d6c9e53d7c890da6d46ceaca4113015b78ba55fbf`; `sm_120a` `477` kernels compiled with `0` register spills; `133/133` CPU pytest passed; static acceptance `5/5 PASS`; engine tree `2a7319eae2fc1818620746647c99707cf517172d` (`8d91a136` equivalent + patch `e372f045`).
- **Greedy sampling payload**: `temperature=0, top_k=1, top_p=1, seed=0`. Default-sampling parity when `top_k` is omitted is NOT claimed.
- **Verification scope**: verified directly on `ea2b841d`: zero-spill 477-kernel build, 133/133 pytest, static 5/5, `fresh40_256` 40/40, cold prefill `M=512`/`M=2048`/`five_domain`/`long10k`, cold concurrency `c=4`/`8`/`16`, `fresh72`/`fresh70` KL, and LOO ablation. Carried over from v1.2 without re-running on `ea2b841d`: `disjoint30_128`, `c=1`/`c=32`, warm prefill, live 6/6, and Export B cross-export greedy3. Isolated `compute-sanitizer` verification of the BF16 MQA16 WAR fix ran on `sm_121a` only (no direct RTX sanitizer claim).
- **Key v1.3 changes vs v1.2**: WAR-hardened M=1 fused megakernels (`B13`) on `sm121_v8` prehad K6 GEMV; reverted `dp4a_4b` on multi-token MoE `tiled4` and `stage2_k5_ks2`; parallel zero-memset `paged_index_topk511`; `cp.async` double-buffered dynamic-SMEM SWA-512 h32; zero-transpose `bf16_kn` `layout=nn` dense prefill + `mqa16_bf16` indexed attention; `moe_cap=2048` and `min_m=33` fixing `c=8` exact parity (`6/8 -> 8/8`); 7 fused DFly2.1 ops with direct `torch.sigmoid` confidence and `c>=4` speculation gate (`SD-14`).
- **`fresh40_256` (cap-256) decode**: `40/40` M1/d3 exact (`9,390/9,390` completion token IDs).
  - M1: `122.55 tok/s` (`8.160 ms/round`, E2E `97.19 tok/s`; `+8.17%` vs v1.2 `113.82`).
  - Adaptive DFly2.1 d3: `160.10 tok/s` (`12.830 ms/round`, `tau = 2.0572`, accept rate `51.81%`, E2E `118.75 tok/s`; `1.306x` vs v1.3 M1, `+3.68%` decode / `-5.29%` ms/round vs v1.2 `155.29 / 13.515`).
  - `five_domain` prefill: `2,553.5 M1 / 2,511.3 d3 tok/s`; `10k` prefill: `2,814.1 M1 / 2,795.0 d3 tok/s`.
- **Cold prefill (v1.3 measured directly on `ea2b841d`)**:
  - `M=512`: `3,613.58 M1 / 3,560.64 d3 tok/s` (`148.08 / 150.06 ms`, `+58.80% / +58.58%` vs v1.2).
  - `M=2048`: `5,979.34 M1 / 5,862.31 d3 tok/s` (`345.18 / 352.23 ms`, `+50.53% / +49.27%` vs v1.2).
- **Matched COLD concurrency (wall E2E ONLY, v1.3 measured on `ea2b841d`)**:
  - `c=4`: `218.65 / 213.50 tok/s` (`4/4` exact)
  - `c=8`: `260.14 / 260.94 tok/s` (`8/8` exact)
  - `c=16`: `288.09 / 288.16 tok/s` (`+12.63% / +14.34%` vs v1.2, `16/16` exact)
  - v1.2 carried-over reference: `c=1` `102.06 / 108.91` (`1/1`), `c=32` `234.36 / 233.02` (`1.083x / 1.081x` vs v1.1, `32/32`).
  - **Disclosure**: warm `c=16` and `c=32` speed ratios are explicitly excluded because prefix-cache reuse differed across arms/builds (`cache_matched_all4: false`).
- **Full receipt**: [receipts/rtx-pro-6000-v1.3-qualification.json](receipts/rtx-pro-6000-v1.3-qualification.json) (archived v1.2 baseline: [receipts/rtx-pro-6000-v1.2-qualification.json](receipts/rtx-pro-6000-v1.2-qualification.json)).

### DGX Spark GB10 (`sm_121a`, Arm64, v1.3.1 core `ed2db8f6` / v1.1 ref `a49415ae`)

- **Provenance**: recipes commit `23bb1a2d6338510cc67b3a4dbf08b7ec65ec8118` (tree `c8cbeb37ae5b84096e177984e6cd2eb8996c0073`, reconstructed from public `50f7e6aa` + `patches/recipes-spark.patch` SHA-256 `a503bba7428a1c942a868cef792c49a9ed94e907538ffc4b5fa21a838bdf8d60`); v1.3.1 core ID `ed2db8f6e794d338408bade7736e1b5b6d9880bd8404e51c503c200f45b9029a` (`36` graphs, `88,367,693,824` bytes, `-392.32 MiB` vs v1.1 `a49415ae`, `0` spills across `476` funcs on `nvcc V13.0.88`, `31/31` pytest, `2,676,608` clean-start FP8 KV tokens); ARM64 binary SHA-256 `57a108401fcc7cc72777c1610e9da2e54fe28b216028bf0ea264883565176b8b`; engine tree `2a7319eae2fc1818620746647c99707cf517172d`.
- **Host state & `SW Power Capping` disclosure**: on Dec 28, the test GB10 host accumulated `10,311,491,495 -> 10,946,578,245 us` in `SW Power Capping` on kernel `7.0.0-1019-nvidia` / driver `595.99.02`, throttling immutable v1.1 core `a49415ae` ~`1.8x` vs Dec 26 unthrottled v1.1 reference numbers. All v1.3.1 Spark ratios below are anchored to same-day Dec 28 paired runs (including a 3-way warm-server ablation in a single 10-minute window); unthrottled Dec 26 v1.1 absolutes remain shown as reference.
- **Key v1.3.1 changes vs v1.3 (`718bce80`)**: raised dense dequant-once dispatch from `M>=64` to `M>=128` (fixing cold `M=64`); added SD-14 `c>=4` speculation gate (`DFLY21_CAPTURED_WIDTHS=(1,2,3,4)`, `speculative_token_capacity=4`, `batch<=2` multi-width capture); aliased MoE scratch in `shared_arena` and raised `moe_cap` from `512` to `2048` (`+21.36%` standalone WT4); wired batched 30-layer `fused_mla_ring_commit_tail_batched` (`15.48x` standalone WT3), 12-layer indexer tail copy, 6 `fused_dfly_*` ops, and fused prefill norms/iHC; rejected bandwidth-neutral `dp4a_4b` on GB10 LPDDR5X.
- **Same-day Dec 28 paired v1.3.1 vs v1.1 ratios (identical power-capped GB10 host)**:
  - `five_domain` M1: decode `12.730 -> 13.007 tok/s` (`+2.18%`, `78.556 -> 76.879 ms/round`, `-2.13%`), prefill `166.13 -> 268.86 tok/s` (`1.618x`), E2E `6.866 -> 8.405 tok/s` (`1.224x`), `prefix_cache_proof` `True` (`22.53x`, `3,372/3,396`).
  - `five_domain` d3: decode `15.911 -> 16.145 tok/s` (`+1.47%`, `120.680 -> 118.750 ms/round`, `-1.60%`, `tau = 1.9172`, accept `60.52%`), prefill `170.17 -> 267.54 tok/s` (`1.572x`), E2E `7.786 -> 9.585 tok/s` (`1.231x`), `prefix_cache_proof` `True` (`22.85x`, `3,372/3,396`).
  - Cold prefill ladder (`12/12` exact): `M=64` `122.84/120.35 -> 139.15/140.69 tok/s` (`+13.3%/+16.9%`, eliminating v1.3's `-12.4%/-10.6%` dip), `M=128` `107.94/108.93 -> 120.65/117.42`, `M=256` `230.03/229.26 -> 285.75/294.17`, `M=512` `199.26/197.33 -> 404.76/407.49` (`2.031x/2.065x`), `M=1024` `128.48/129.71 -> 245.64/247.54` (`1.912x/1.908x`), `M=2048` `196.50/198.34 -> 334.60/333.13` (`1.703x/1.680x`), `split_5208` `211.80/177.15 -> 286.59/284.95` (`1.353x/1.609x`).
  - Concurrency wall E2E (`61/61` exact, `32/32` isolated `M1==d3`): `c=1` `12.31/13.99`, `c=4` `25.47/25.53` (`+4.1%/+7.3%`), `c=8` `32.32/32.12` (`+4.1%/+6.9%`), `c=16` `32.66/32.94` (`+3.6%/+5.5%`), `c=32` `33.36/32.95` (`+3.5%/+3.1%` vs v1.3 `718bce80`).
  - Paired 3-way warm ablation (`v1.1` vs v1.3 `718bce80` vs v1.3.1 `23bb1a2d`, `0.0 MiB` VmSwap): `p_code` prefill `51.22/52.39 -> 40.89/40.57 -> 57.66/57.02`, `p_math` prefill `79.74/84.75 -> 69.47/69.66 -> 90.72/92.46`, `p_pf2048` prefill `200.90/201.27 -> 339.00/337.98 -> 388.74/391.18` (`1.935x/1.943x` vs v1.1).
  - Memory & swap: `peak_gib = 110.341-111.724 GiB`, `post_vision_delta_mib = 0.0`. Warm ablation (all 6 runs) and `d3` prefill/concurrency/acceptance measured `0.0 MiB` VmSwap and `0` `pswpout`; immediately post-export `M1` started at `294.23 MiB` (`5dom`) / `289.84 MiB` (`conc`) VmSwap with `0.0 MiB` under-load delta and `0` `pswpout`; `d3` `five_domain` started at `95.47 MiB` with `+12.05 MiB` delta (`2,960` `pswpout`).
  - v1.3.1 live gates: `20/20` five-domain parity, `12/12` prefill parity, `61/61` concurrency exact, `6/6` live acceptance (M1 and d3), `11/11` structured outputs (M1 and d3).
  - Full receipt: [receipts/dgx-spark-v1.3.1-qualification.json](receipts/dgx-spark-v1.3.1-qualification.json) (archived Wave-1 v1.3 receipt: [receipts/dgx-spark-v1.3-qualification.json](receipts/dgx-spark-v1.3-qualification.json)).
- **Greedy sampling payload**: `temperature=0, top_k=1, top_p=1, seed=42`. Default-sampling parity when `top_k` is omitted is NOT claimed.
- **Unthrottled Dec 26 v1.1 reference (`five_domain`, core `a49415ae`, `20/20` prompts, `4,588/4,588` exact output tokens)**:
  - M1: `23.245 tok/s` (`43.020 ms/round`, `2.03x` vs RC1 `11.432`, 5-domain prefill `466.47 tok/s`).
  - Adaptive DFly2.1 d3: `33.48 tok/s` (`64.025 ms/round`, `tau = 2.1436`, accept rate `56.29%`, `1.440x` vs v1.1 M1, `2.18x` vs RC1 `15.387`, 5-domain prefill `448.64 tok/s`).
  - Matched 5-domain prefill speedup vs RC1: `8.79x` M1 / `8.33x` d3 (`466.47 / 448.64` vs RC1 `53.08 / 53.84 tok/s`).
  - Per-domain DFly2.1 d3 decode: `chat` `27.672`, `code` `41.595`, `long_context` `25.026`, `reasoning` `40.50`, `tools` `42.951` tok/s.
  - Mixed-cache 8-slot concurrency wall E2E (v1.1 ref, `61/61` exact): `c=16` `73.88 / 72.39`, `c=32` `75.49 / 73.81 tok/s`; cold prefill `M=2048` `524.86 / 532.89 tok/s`.
  - Cross-build exact match vs RC1 M1: `1/20`.
- **Diagnostic disclosures**:
  - **Earlier Spark 48-vs-40 snapshot eviction miss**: both RC1 and v1.1 allocate `40` shared snapshot slots; the earlier `3,396`-token prefix miss occurred after `48` snapshots from the 20-prompt 5-domain run competed for those `40` slots (fresh starts hit `3,372/3,396` tokens and long-cache hit `5,184` tokens). On v1.3.1 (`23bb1a2d`), both `M1` (`22.53x`) and `d3` (`22.85x`) `3,396`-token `prefix_cache_proof` runs passed cleanly.
  - **TF32 `18-ULP` diagnostic**: `stage3_tf32_worst_outlier_swa_s64_p0` (coord `[1, 41, 149]`, cand `0.00138092` vs ref `0.00151599`, abs err `0.00013507`, `18 ULP`) fails under the original `1-ULP` criterion; the 3-way FP32 audit and all live/KL gates passed.
  - **KL (FP8 KV)**: v1.3.1 `fresh72` `0.009882` (`96.770%` top-1), `fresh70` `0.010303` (`96.685%` top-1); v1.3 ref `0.009862` (`96.903%`) / `0.010272` (`96.827%`); v1.1 ref `fresh72` `0.009757` (`97.002%` top-1, `37,556` pos), `fresh70` sensitivity excl. `fresh0027`, `fresh0042` `0.010188` (`96.923%` top-1, `35,419` pos).
