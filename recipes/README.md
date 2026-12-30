# TP1 launch profiles (v1.3.1)

Both wrappers call [install.sh](../install.sh) with a fixed target profile. The matching JSON files describe the default export and serving arguments. Run from the repository root.

> [!IMPORTANT]
> **Blackwell-only (`sm_120` / `sm_121`, CC >= 12.0, CUDA 13.0+) & Local NVMe SSD (`>= 220 GiB` free)**: run `./install.sh --check` before downloading ~212 GB (~85 GB EXL3+DFly6 from `aktor-lab/Hy4.1-Flash-EXL3-4.0bpw` + ~127 GB four unmodified upstream BF16 Engram shards from `tencent/Hy4.1-flash` at revision `e08355106a4203e212bc512c809912a28d2509ff`). Do NOT place `--dir`, prefix cache, or the 127 GB SSD-Engram shards on HDD or NAS/network mounts.

| Profile | Manifest | Preview |
| --- | --- | --- |
| RTX PRO 6000 Blackwell · x86-64 · 96 GiB | [RTX JSON](rtx-pro-6000-96gb.json) | `./recipes/start-rtx-pro-6000.sh --dry-run` |
| DGX Spark GB10 · Arm64 · 121 GiB UMA | [Spark JSON](dgx-spark-gb10-tp1.json) | `./recipes/start-dgx-spark-tp1.sh --dry-run` |

Replace `--dry-run` with `--check` on the target machine. Omit both flags to build, export and serve. [Manual setup](../docs/MANUAL_INSTALL.md) covers public base + patch reconstruction, matching alternative checkpoints, pin verification and agentic tool-calling curl examples (`reasoning_effort`, explicit greedy parameters and `strict: true` schemas).

- **Public bases & verified v1.3.3 patches**: `install.sh` clones public `https://github.com/NVIDIA/hyperflare-inference.git` at `bdf5b56842e610a28c72d32d6b3b3f5afd42b9be` and public `https://github.com/local-inference-lab/hyperflare-blackwell-recipes.git` at `50f7e6aa9b6c5182331c9f6e1479623bb8222491`, verifies every bundled patch SHA-256 against [install-pins.json](../patches/install-pins.json), applies the five ordered engine patches plus the target architecture recipe patch (`recipes-rtx.patch` for `sm_120a` tree `4a951d01c2cf730e6fe43c57fbf313f2652281f6`, commit `ea2b841d3071dff94b12c6b4e96a430f7b6323b7`, or `recipes-spark.patch` for `sm_121a` tree `c8cbeb37ae5b84096e177984e6cd2eb8996c0073`, commit `23bb1a2d6338510cc67b3a4dbf08b7ec65ec8118`), and asserts exact `git write-tree` hashes before building.
- **Weights & verification**: fetch the 11 EXL3+DFly6 shards (`84.98 GB`) from `aktor-lab/Hy4.1-Flash-EXL3-4.0bpw` and the four unmodified upstream BF16 Engram shards (`118.02 GiB` / ~127 GB, `model-00{001,040,072,102}-of-00132.safetensors`) directly from `tencent/Hy4.1-flash` (`e08355106a4203e212bc512c809912a28d2509ff`) into the same `--local-dir` (zero filename collision; avoids re-hosting 127 GB of bit-identical upstream weights). `scripts/check_checkpoint.py --link-engram --verify-checksums` links legacy `ngram_bf16_0X_` aliases only if `model.safetensors.index.json` references them and verifies SHA-256 digests automatically (pass `--skip-checksums` to skip hashing).
- **Export**: uses `--gpus 0 --engram-storage disk --kv-cache-dtype fp8 --speculative-method dfly21 --mtp-draft-tokens 3`. SigLIP2 vision stays enabled. DFly2.1 uses adaptive `confidence_head_with_lc`. The Hy frontend selects `HY_V4_ARGUMENT_TAGS` (wire-11). The exported core embeds the `1,048,576` context length and adaptive DFly2.1 verification policy.
- **Serve (RTX PRO 6000)**: uses `--gpus 0 --embedding-table-storage disk --kv-cache-limit memory --prefix-cache-disk <dir>/prefix_cache --mtp-draft-tokens 3` (`0` for plain M1 decode; no forced `--memory-limit`, allocating `1,131,264` FP8 MLA KV slots for full `1M` context).
- **Serve (DGX Spark GB10)**: uses the verified v1.3.1 flags `--gpus 0 --embedding-table-storage disk --embedding-table-cache-size 512M --memory-limit -10G --kv-cache-limit auto --prefix-cache-disk <dir>/prefix_cache --mtp-draft-tokens 3` (`0` for plain M1 decode). Explicitly omit `--context` and `--mtp-adaptive-verification` on `flare run` because the prepared core already provides both. Under `-10G` headroom, v1.3.1 allocates `2,676,608` FP8 KV tokens on clean starts (vs v1.1 reference `2,672,512` M1 / `2,653,312` d3).
- **Overrides**: include `--device`, `--kv-cache-limit`, `--embedding-table-cache-size`, `--context` (maps to `--kv-cache-limit N` when `--kv-cache-limit` is unset), `--prefix-cache-disk <DIR|off>`, `--prefix-cache-memory <SIZE>`, `--max-concurrency`, `--memory-limit`, `--two-stage-lm-head`, `--skip-checksums`, `--host`, `--port`, `--dir` and `--export-only`.

```bash
./recipes/start-dgx-spark-tp1.sh --dry-run
./recipes/start-rtx-pro-6000.sh --dry-run --prefix-cache-memory 16G --two-stage-lm-head --device 0
./install.sh --help
```

The optional [flare-config.example.toml](flare-config.example.toml) sets runtime defaults (`embedding_table_storage = "disk"`, `kv_cache_limit = "auto"`, and local NVMe `[paths] prefix_cache`) when passed via `--config` to `flare run`. Context, KV dtype, the parser, vision and adaptive draft graphs are part of the exported core.

## Optional Future Slot (Not Currently Supported)

A 32 GB VRAM + Host RAM Expert Offload profile slot is reserved in [ENGINE_PIN.json](../ENGINE_PIN.json) (`optional_offload_32gb`, currently `supported: false`) and will only be populated if verified 32 GB cap qualification receipts pass.
