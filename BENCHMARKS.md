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

We froze Candidate B before scoring `fresh_confirm_72` (72 prompts across nine domains, `37,556` scored positions). A dense stride-1 disjointness audit confirmed zero scored-span 24-gram overlaps with `calib_640` and zero ID or exact-hash overlaps with `heldout_240`, while identifying two partial scored-span 24-gram overlaps with `heldout_240` (`fresh0027`, `fresh0042`). We report both the full 72-item result and the 70-item sensitivity result excluding those two items (`35,419` positions).

| Engine and KV | Split | Anchor KL | Candidate B KL | Change vs anchor | Candidate B top-1 |
| --- | --- | ---: | ---: | ---: | ---: |
| ExLlamaV3 BF16 | `fresh_confirm_72` (72 items) | 0.010416 | 0.009132 | -12.32% | 97.06% |
| ExLlamaV3 Q8 | `fresh_confirm_72` (72 items) | 0.010418 | 0.009390 | -9.87% | 96.93% |
| Hyperflare FP8 (RTX frozen core `00705d84`) | `fresh_confirm_72` (72 items, 37,556 pos) | No paired anchor | 0.009756 | N/A | 96.893% |
| Hyperflare FP8 (RTX frozen core `00705d84`) | Sensitivity excl. `fresh0027`, `fresh0042` (70 items, 35,419 pos) | No paired anchor | 0.010183 | N/A | 96.812% |
| Hyperflare FP8 (DGX Spark GB10 core `21a9daca`) | `fresh_confirm_72` (72 items, 37,556 pos) | No paired anchor | 0.009953 | N/A | 96.9752% |
| Hyperflare FP8 (DGX Spark GB10 core `21a9daca`) | Sensitivity excl. `fresh0027`, `fresh0042` (70 items, 35,419 pos) | No paired anchor | 0.010386 | N/A | 96.9056% |
| Hyperflare BF16 | `fresh_confirm_72` (72 items) | No paired anchor | 0.009442 | N/A | 96.95% |

Hyperflare BF16 KV is **0.000052 KL** above ExLlamaV3 Q8 KV. The reused BF16 improvement and this fresh result come from different splits.

**DGX Spark GB10 (`sm_121a`) fidelity status**: Spark Candidate B greedy output IDs match `4,513/4,513` (`20/20` prompts) across M1 and adaptive DFly2.1 d3 arms. Spark-specific Candidate B FP8 KV KL (`job-142aef254b`, `fully_qualified`, full FP32 K8 `lm_head`, `0 B` Engram VRAM; summary SHA-256 `58d065cbef234aff278ab554f3f4de43cbb165bd5cc0f2cdab75d34527431e55`) passed with **0.004893 mean KL** (`0.0048934221`, `98.0278%` top-1, `23,759/24,237` scored positions; receipt SHA-256 `433d7652231a1e4230118b01a73eaf75425079f83e70b7535c326682eb1d8f8a`) on `locked20` (`heldout_240` locked 20 prompts), **0.009953 mean KL** (`0.0099525392`, `96.9752%` top-1, `36,420/37,556` scored positions; receipt SHA-256 `edce54c1514c72fec89c38141c8ea801cb2314bb846fab9a47d7656604671b39`) on `fresh_confirm_72`, and **0.010386 mean KL** (`0.01038561`, `96.9056%` top-1, `34,323/35,419` scored positions) on the `fresh70` sensitivity split excluding the two partial `heldout_240` scored-span 24-gram overlaps (`fresh0027`, `fresh0042`). Prior anchor KL results are excluded and never reused for Spark Candidate B.

## Memory and context

| Allocation | Size | Scope |
| --- | ---: | --- |
| Backbone | 77.456 GiB | Candidate B |
| DFly2.1 | 0.640 GiB | EXL3 6.0 bpw |
| Vision | ~0.87 GiB | BF16 SigLIP2 |
| **Resident stack** | **78.97 GiB** | Before KV, graph and runtime overhead |
| Engram on NVMe | 118.02 GiB (~127 GB) | Four BF16 shards, 0 B GPU VRAM (`disk` mode) |
| RTX PRO 6000 FP8 MLA KV | 9.6 GiB | `1,147,008` KV slots (`1,048,576` context), sampled VRAM `95,049 MiB` M1 / `95,089 MiB` (`92.86 GiB`) d3 (`0.0 MiB` post-vision delta, `97,887 MiB` total), host VM HWM `5.841 GiB` |
| DGX Spark FP8 MLA KV (`--memory-limit -10G`) | 9.85 GiB (M1) / 9.31 GiB (d3) | `1,211,520` (M1) / `1,144,448` (d3) KV tokens (`1,048,576` context), sampled system memory `112.07 GiB` M1 / `111.46 GiB` d3, five-domain peak process swap `1,058.84 MiB` M1 / `1,771.68 MiB` d3 |

- **RTX PRO 6000 Blackwell** (`sm_120a`, 96 GiB GDDR7, TP1) fits the full stack, native `1,048,576`-token context, disk prefix cache and shared KV pool. VRAM figures are periodic 0.5s `nvidia-smi` samples (not continuous CUDA allocator peak). The launcher defaults to `--kv-cache-limit memory` with no artificial `--memory-limit`.
- **DGX Spark GB10** (`sm_121a`, Arm64, TP1, 121 GiB UMA) uses single-copy residency when `cudaDevAttrIntegrated != 0`. Verified qualified launch flags are `--embedding-table-storage disk --embedding-table-cache-size 512M --kv-cache-limit auto --memory-limit -10G --mtp-draft-tokens 3` (omitting both `--context` and `--mtp-adaptive-verification`, which come from the exported core). Explicit `-10G` headroom qualifies full `1,048,576` (1M) context (`1,211,520` M1 / `1,144,448` adaptive FP8 KV tokens). A `-12G` diagnostic reserve yielded only `917,504` KV tokens (`< 1,048,576`). Because the static scanner found zero direct serve commands for context, 1M context evidence on Spark is live `6/6` plus the live KV allocations (`1,211,520` M1 / `1,144,448` adaptive covering `1,048,576`).

## Live Hyperflare qualification

| Live Hyperflare metric | RTX PRO 6000 Blackwell | DGX Spark GB10 (TP1) |
| --- | --- | --- |
| Decode (tok/s) | 103.07 -> 128.02 tok/s (1.242x, DFly2.1 d3) | 11.43 -> 15.39 tok/s (1.346x, DFly2.1 d3) |
| Latency (ms/round) | 9.702 -> 14.277 ms/round | 87.471 -> 134.877 ms/round |
| Tau (tok/round) | 1.8278 (40/40 exact) | 2.0753 (20/20 prompts, 4,513/4,513 IDs exact) |
| Concurrency | 182.12 -> 185.20 tok/s (c=16 wall e2e, 67/67 exact) | 24.97 M1 / 23.91 d3 tok/s (B4 wall e2e; B2 14.47 / 14.13) |
| Prefill (tok/s) | 377.24 M1 vs 376.33 d3 tok/s (uncached / TTFT) | 53.1 M1 -> 53.8 d3 tok/s |

### RTX PRO 6000 Blackwell (`sm_120a`, frozen core `00705d84`)

- **Provenance**: frozen core SHA-256 `00705d8482ad7ca46dbbe6ea9f6f0ab7e7af159b9fa9ead0fcd2dd5530488115`; recipes `9850b49e7136c9a49367215167d8aafaad61db1a` (tree `6bc4c354af98c6bf2fc45f904bba04ec05d50b92`, reconstructed from public `50f7e6aa` + `patches/recipes-rtx.patch`); engine tree `2a7319eae2fc1818620746647c99707cf517172d` (reconstructed from public `bdf5b568` + engine patches `01`, `02`, `03`; `8d91a136` equivalent + patch `e372f045`).
- **`locked40` 5-domain decode**: M1 `103.07 tok/s` (`9.702 ms/round`, `tau = 1.0`, `e2e = 40.44`) -> Hessian DFly2.1 adaptive d3 `128.02 tok/s` (`1.2421x`, `tau = 1.8278`, `14.277 ms/round`, `e2e = 43.70`, `accept_rate = 50.76%`, `40/40` exact parity).
  - Per-domain decode (M1 -> d3): `chat_multilingual` `104.96 -> 113.82`, `code` `103.98 -> 161.94`, `long_and_prose` `98.79 -> 104.79`, `reasoning` `104.28 -> 165.95`, `tool_json` `101.32 -> 183.79` tok/s.
  - vs ExLlamaV3 Candidate B: M1 `103.07` vs `68.89` (`1.4962x`), DFly2.1 d3 `128.02` vs `91.33` (`1.4017x`).
- **`fresh16` confirmation decode**: M1 `104.96` -> DFly2.1 d3 `120.21 tok/s` (`tau = 1.5909`, `13.234 ms/round`, `16/16` exact).
- **Concurrency (wall e2e, `67/67` exact across 7 waves)**: `c=16` `182.12` (M1) -> `185.20 tok/s` (DFly2.1 d3; `wall_decode_tok_s` `181.29 -> 184.37`). DFly2.1 d3 waves: `wave1_cold` c=3 `141.16`, `wave2_warm` c=3 `181.25`, `c=1` `118.37`, `c=4` `179.29`, `c=8` `170.72`, `c=16` `185.20`, `c=32` `170.67` tok/s.
- **Uncached prefill** (`53,915` uncached prompt tokens / aggregate TTFT): `377.24` (M1) vs `376.33 tok/s` (DFly2.1 d3).
- **Acceptance gates**: static `5/5`, live `6/6` (vision + tools), structured `9/9`, prefix cache cold->warm `0 -> 605/605` (exact raw token IDs), exact parity `40/40` locked + `16/16` fresh + `67/67` concurrent.

### DGX Spark GB10 (`sm_121a`, Arm64, core `21a9daca`)

- **Provenance**: core ID `21a9daca298110d39c959efaac2a66890aaf33823e1f3fb9da21e527df0c735e` (`21a9daca`), ARM64 binary SHA-256 `57a108401fcc7cc72777c1610e9da2e54fe28b216028bf0ea264883565176b8b` (`57a10840`); recipes `ed42f484c57b268de94ddefe9f5601219f9bda0e` (tree `7effe6562ee6c887ec80891920b1badbca58e3e8`, reconstructed from public `50f7e6aa` + `patches/recipes-spark.patch`); engine tree `2a7319eae2fc1818620746647c99707cf517172d` (`8d91a136` equivalent + patch `e372f045`).
- **`five_domain` decode** (20 prompts, `4,513` completion / `4,493` decode tokens): M1 `11.43` (`11.432`) -> Hessian DFly2.1 adaptive d3 `15.39` (`15.387`) `tok/s` (`1.346x`, `tau = 2.0753`, `87.471 -> 134.877 ms/round`).
  - Per-domain DFly2.1 d3 decode: `chat` `12.24`, `code` `18.61`, `long_context` `12.01`, `reasoning` `18.23`, `tools` `21.52` tok/s.
- **Prefill (`five_domain`)**: M1 `53.1` (`53.08`) -> DFly2.1 adaptive d3 `53.8` (`53.84`) `tok/s`.
- **Concurrency (wall e2e only)**: `B2` `14.47` (M1) vs `14.13` (adaptive d3) `tok/s` (`2/2` exact + reordered `B2` `2/2` exact); `B4` `24.97` (M1) vs `23.91` (adaptive d3) `tok/s` (`4/4` exact).
- **Acceptance gates & parity**: static `5/5`, live `6/6`, structured `11/11`, `4,513/4,513` output IDs exact (`20/20` prompts), `B2` `2/2`, reordered `B2` `2/2`, `B4` `4/4`, adaptive prefix cache warm `3,372/3,396` vs `0` cold (`84.63x` adaptive / `84.82x` M1 TTFT speedup).
- **Context evidence**: live `6/6` plus live KV allocations `1,211,520` (M1) / `1,144,448` (adaptive d3) covering `1,048,576` context under `--memory-limit -10G`.
- **Spark KL (`job-142aef254b`, `fully_qualified`, FP8 KV, full FP32 K8 `lm_head`, `0 B` Engram VRAM, summary SHA-256 `58d065cbef234aff278ab554f3f4de43cbb165bd5cc0f2cdab75d34527431e55`)**: `locked20` `0.004893` mean KL (`98.0278%` top-1, `23,759/24,237`, receipt SHA-256 `433d7652231a1e4230118b01a73eaf75425079f83e70b7535c326682eb1d8f8a`); `fresh_confirm_72` `0.009953` mean KL (`96.9752%` top-1, `36,420/37,556`, receipt SHA-256 `edce54c1514c72fec89c38141c8ea801cb2314bb846fab9a47d7656604671b39`); `fresh70` sensitivity excl. `fresh0027`, `fresh0042` `0.010386` mean KL (`96.9056%` top-1, `34,323/35,419`). Prior anchor KL excluded.
