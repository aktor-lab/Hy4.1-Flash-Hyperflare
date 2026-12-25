# Hy4.1-Flash Hyperflare staging checklist

Equal collaborators **Lasse (@lasse_ai)** and **Niklas Lenz (@niklaslenz_ai)**.

1. Read [README.md](README.md), [ENGINE_PIN.json](ENGINE_PIN.json) and [the manual](docs/MANUAL_INSTALL.md). Keep this kit private until the release owner authorizes publication. End each commit message with `Co-authored-by: Niklas Lenz <236170788+Nipale-ai@users.noreply.github.com>`.
2. Start with `./install.sh --dry-run --gpu pro6000` or `--gpu spark`. On the target use `./install.sh --check`. Confirm Blackwell, CUDA 13.0+, sufficient memory and 220 GiB free on NVMe. Reuse local weights and avoid driver or toolkit changes.
3. For an authorized launch verify the recipe branch and ancestry, runtime revision and wire-11 support. Record the full HEADs. Verify the consolidated Candidate B snapshot before export. Keep the four BF16 Engram shards on disk.
4. Use the [profile wrappers](recipes/README.md) or `--export-only`. Pass the exported core to `flare run`. Confirm FP8 MLA KV, SigLIP2, adaptive DFly2.1 depth 3 and `HY_V4_ARGUMENT_TAGS`. Check text, an image and a nested tool call before measuring performance.
5. Follow the [aktor-verify instructions](docs/MANUAL_INSTALL.md). Preserve original receipts. Keep fresh and reused results separate. Record the locked five-domain suite before replacing any speed or final pin placeholders in [BENCHMARKS.md](BENCHMARKS.md), the README and machine-readable metadata.
6. Run the offline gates from the repository root.

```bash
CUDA_VISIBLE_DEVICES="" bash scripts/test_install_sh.sh
CUDA_VISIBLE_DEVICES="" python3 scripts/test_repo_hygiene.py
```

Update artwork through [the renderer](assets/README.md). Check the spelling of TENCENT HUNYUAN, the two handles, all visible claims and the 1280x640 crop. Keep private paths, internal addresses, weights, credentials, typographic long dashes and unqualified performance figures out of this repository.
