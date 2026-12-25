# Manual setup and verification

[Serving kit](../README.md) · [Recipes](../recipes/README.md) · [Fidelity and memory](../BENCHMARKS.md)

**Private staging** · Equal collaborators Lasse (@lasse_ai) and Niklas Lenz (@niklaslenz_ai)

## 1. Check the target

Use Linux with a 96 GiB RTX PRO 6000 Blackwell on x86-64 or a 121 GiB DGX Spark GB10 on Arm64. The installer checks compute capability 12.0+, at least 88,000 MiB on the discrete profile or 121 GiB on Spark, CUDA Toolkit 13.0+, Git, Python 3, `uv`, Rust `cargo`, `nvcc`, `hf` and 220 GiB free. Use NVMe and budget extra room for build products and exported cores. Configure read access to the private Git and HF repositories before downloading.

Start in the root of this kit. Use a single shell for the commands below. Select the same device for preflight, export and serving.

```bash
kit=$PWD
work="$kit/.hy41-flash"
device=0
./install.sh --dry-run --device "$device" --dir "$work"
./install.sh --check --device "$device" --dir "$work"
```

For the automated path run `./install.sh` or a [profile wrapper](../recipes/README.md). For a manual build continue below.

## 2. Verify staging pins

Read [ENGINE_PIN.json](../ENGINE_PIN.json) before cloning. The private recipe branch contains the Hy4.1 work on top of `01dd5807`. That base alone is insufficient. The Helios runtime revision `8d91a136` may require a local staging checkout. If access or a pin check fails, stop and obtain the matching checkout. Never substitute an unverified branch tip.

```bash
set -euo pipefail
mkdir -p "$work/cores" "$work/weights"
recipes="$work/hyperflare-recipes"
runtime="$work/hyperflare-inference"
git clone --branch feat/hy41-flash-exl3 https://github.com/aktor-lab/hyperflare-recipes.git "$recipes"
git clone https://github.com/NVIDIA/hyperflare-inference.git "$runtime"
git -C "$runtime" checkout --detach 8d91a136
test "$(git -C "$recipes" branch --show-current)" = feat/hy41-flash-exl3
git -C "$recipes" merge-base --is-ancestor 01dd5807 HEAD
test -f "$recipes/hyperflare_recipes/recipes/hy41_flash/recipe.py"
test "$(git -C "$runtime" rev-parse --short=8 HEAD)" = 8d91a136
grep -q HY_V4_ARGUMENT_TAGS "$runtime/ignition/preparation/runtime_core_pb2.py"
git -C "$recipes" rev-parse HEAD
git -C "$runtime" rev-parse HEAD
```

For existing checkouts skip cloning and verify both trees. Record their full HEADs. Final public pins are [PENDING FINAL QUALIFICATION RECEIPTS].

## 3. Build the client and runtime

Use Python 3.12. Resolve Ignition, Heliopause and the preparation dependencies from the checked-out runtime so export and serving agree on wire-11. Install the recipe entry point in that same environment. Keep `--no-sync` on subsequent `uv run` commands.

```bash
uv sync --directory "$runtime" --python 3.12 --extra prepare
uv pip install --python "$runtime/.venv/bin/python" --no-deps --editable "$recipes"
cargo build --locked --release --manifest-path "$runtime/flare-cli/Cargo.toml"
flare="$runtime/flare-cli/target/release/flare"
```

## 4. Download and inspect Candidate B

```bash
model="$work/weights/Hy4.1-Flash-EXL3-4.0bpw"
hf download aktor-lab/Hy4.1-Flash-EXL3-4.0bpw --local-dir "$model"
python3 "$kit/scripts/check_checkpoint.py" "$model" dfly6
```

The staging snapshot consolidates the four EXL3 overlays and DFly6. Keep the four `ngram_bf16_*` shards alongside the index. The checker inspects the configuration, indexed files, vision keys, Engram layers and drafter format. This is a structural check. Record the HF revision and verify file hashes against the distributor's receipts when available.

**Alternate drafters** use the same Candidate B backbone and vision weights with matching DFly2.1 layers. To use `--drafter fp8` or `--drafter bf16`, place the complete corresponding consolidated snapshot in `$work/weights/fp8` or `$work/weights/bf16`. The installer validates those local tensors. The default HF package supplies only DFly6. To disable drafting on that package, use `--drafter off`.

## 5. Export the core

Write a workspace-local config for the core cache. See [the TOML example](../recipes/flare-config.example.toml) for server defaults.

```bash
config="$work/cores/export-config.toml"
python3 -c 'import json,sys; print("[paths]\ncore_cache = " + json.dumps(sys.argv[1]))' "$work/cores" > "$config"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  uv run --directory "$runtime" --no-sync ignition export "$model" \
  --config "$config" --gpus "$device" --engram-storage disk --kv-cache-dtype fp8 \
  --speculative-method dfly21 --mtp-draft-tokens 3 2>&1 | tee "$work/export.log"
core=$(sed -n 's/^.*Exported cache entry:[[:space:]]*//p' "$work/export.log" | tail -n 1 | tr -d '\r')
test -n "$core" && test -e "$core" || exit 1
```

The recipe includes SigLIP2 by default. Adaptive DFly2.1 uses `confidence_head_with_lc`. Add `--two-stage-lm-head` for the optional TP1 shortlist. For plain decode replace both speculative options with `--no-mtp` and omit the draft flag at launch. Export prepares the native context. The launcher's `--context N` maps to the runtime's shared KV target.

## 6. Serve and smoke test

```bash
"$flare" run "$core" --config "$config" --gpus "$device" \
  --host 127.0.0.1 --port 8000 --embedding-table-storage disk \
  --kv-cache-limit 1048576 --mtp-draft-tokens 3
```

Use the exported cache entry for `flare run`. Keep the server running. In another shell at the kit root, inspect the model ID and send a short prompt.

```bash
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Hy4.1-Flash","messages":[{"role":"user","content":"Reply with OK."}],"reasoning_effort":"no_think","max_tokens":32}'
```

For tools send OpenAI-compatible `tools` definitions and inspect `message.tool_calls`. The Hy frontend encodes `<tool_calls:opensource>` with `ToolParserKind::HY_V4_ARGUMENT_TAGS` (wire-11). Confirm a nested argument round trip before qualifying a new build. Also send a local test image to confirm SigLIP2 processing.

## 7. Record an independent receipt

From the kit root, use the actual running runtime commit and [aktor.json](../aktor.json).

```bash
verify=(uvx --from git+https://github.com/aktor-lab/aktor-verify@v0.1.6 aktor-verify)
"${verify[@]}" --url http://127.0.0.1:8000/v1 --recipe ./aktor.json \
  --engine-version "$(git -C .hy41-flash/hyperflare-inference rev-parse --short=8 HEAD)" --yes
"${verify[@]}" --check receipt.json
```

Use the emitted receipt path if it differs. Exit 0 means the configured checks passed. Exit 1 indicates a tool error, 2 a sanity failure and 3 a result below a configured range. This staging manifest has no speed thresholds. Keep the original `receipt.json` and `receipt.png` together and report the separate [qualification results](../BENCHMARKS.md).
