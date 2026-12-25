# TP1 launch profiles

Both wrappers call [install.sh](../install.sh) with a fixed target profile. The matching JSON files describe the default export and serving arguments. Run from the repository root.

| Profile | Manifest | Preview |
| --- | --- | --- |
| RTX PRO 6000 Blackwell · x86-64 · 96 GiB | [RTX JSON](rtx-pro-6000-96gb.json) | `./recipes/start-rtx-pro-6000.sh --dry-run` |
| DGX Spark GB10 · Arm64 · 121 GiB UMA | [Spark JSON](dgx-spark-gb10-tp1.json) | `./recipes/start-dgx-spark-tp1.sh --dry-run` |

Replace `--dry-run` with `--check` on the target machine. Omit both flags to build, export and serve. [Manual setup](../docs/MANUAL_INSTALL.md) covers private staging access, matching alternative checkpoints and pin verification.

- **Export** uses `--engram-storage disk --kv-cache-dtype fp8 --speculative-method dfly21 --mtp-draft-tokens 3`. Vision stays enabled. DFly2.1 uses adaptive `confidence_head_with_lc`. The Hy frontend selects `HY_V4_ARGUMENT_TAGS` (wire-11).
- **Serve** uses `--embedding-table-storage disk --kv-cache-limit 1048576 --mtp-draft-tokens 3`. The launcher maps `--context` to the shared KV target. Memory pressure and other active requests can reduce available context.
- **Overrides** include `--device`, `--max-concurrency`, `--memory-limit`, `--two-stage-lm-head`, `--host`, `--port`, `--dir` and `--export-only`. Spark operators can reserve memory for the OS and Engram page cache with a negative memory limit.

```bash
./recipes/start-dgx-spark-tp1.sh --dry-run --memory-limit 96G --context 262144
./recipes/start-rtx-pro-6000.sh --dry-run --two-stage-lm-head --device 0
./install.sh --help
```

The optional [flare-config.example.toml](flare-config.example.toml) sets runtime defaults when passed via `--config` to `flare run`. KV dtype, the parser, vision and draft graphs are part of the exported core.
