# Manual setup and verification

[Serving kit](../README.md) · [Recipes](../recipes/README.md) · [Fidelity and memory](../BENCHMARKS.md)

**Private staging** · Equal collaborators Lasse (@lasse_ai) and Niklas Lenz (@niklaslenz_ai)

## 1. Check the target

> [!IMPORTANT]
> **Blackwell-only & Local NVMe SSD**: Hy4.1-Flash EXL3 requires a Blackwell GPU (`sm_120` RTX PRO 6000 96 GB on x86-64, or `sm_121` DGX Spark GB10 121 GiB UMA on Arm64) with compute capability `>= 12.0` and CUDA Toolkit `13.0+`. Pre-Blackwell GPUs (`RTX 4090`, `3090`, `A100`, `H100`) and 16-32 GB consumer cards are unsupported. Run `./install.sh --check` before downloading ~212 GB.
>
> Place `$work` (`--dir`), the ~85 GB EXL3+DFly6 checkpoint, the ~127 GB (118.02 GiB) upstream BF16 SSD-Engram shards, exported core cache and disk prefix cache on a **local NVMe SSD** with at least `220 GiB` free. **Do NOT use HDD, NAS, or network mounts.**

The installer checks compute capability 12.0+, at least 88,000 MiB on the discrete profile or 121 GiB on Spark, CUDA Toolkit 13.0+, Git, Python 3, `uv`, Rust `cargo`, `nvcc`, `hf` and 220 GiB free. Budget extra local NVMe room for build products, exported cores and the disk prefix cache. Configure read access to the private Git and HF repositories before downloading.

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

Download the 11 consolidated EXL3+DFly6 shards plus metadata (~85 GB / 84.98 GB) from `aktor-lab/Hy4.1-Flash-EXL3-4.0bpw` and the four unmodified BF16 Engram shards (~127 GB / 118.02 GiB) directly from `tencent/Hy4.1-flash` at pinned revision `e08355106a4203e212bc512c809912a28d2509ff` into the same local directory:

```bash
model="$work/weights/Hy4.1-Flash-EXL3-4.0bpw"
hf download aktor-lab/Hy4.1-Flash-EXL3-4.0bpw --local-dir "$model"
hf download tencent/Hy4.1-flash \
  --revision e08355106a4203e212bc512c809912a28d2509ff \
  --include model-00001-of-00132.safetensors \
  --include model-00040-of-00132.safetensors \
  --include model-00072-of-00132.safetensors \
  --include model-00102-of-00132.safetensors \
  --local-dir "$model"
python3 "$kit/scripts/check_checkpoint.py" "$model" dfly6 \
  --link-engram --verify-checksums --pin "$kit/ENGINE_PIN.json"
```

Fetching the four Engram shards directly from Tencent avoids duplicating and re-hosting 127 GB of bit-identical upstream weights while keeping `aktor-lab/Hy4.1-Flash-EXL3-4.0bpw` focused on our 84.98 GB EXL3 + Hessian DFly6 checkpoint and metadata. There is zero filename collision between the 11 EXL3 shards (`model-00001-of-00011.safetensors` through `model-00011-of-00011.safetensors`) and the four upstream Engram shards (`model-00001-of-00132.safetensors`, `model-00040-of-00132.safetensors`, `model-00072-of-00132.safetensors`, `model-00102-of-00132.safetensors`).

Hyperflare resolves whatever shard names `model.safetensors.index.json` lists. When the index points directly at `model-00*-of-00132.safetensors`, `check_checkpoint.py --link-engram` creates zero symlinks. When an index uses legacy `ngram_bf16_0X_model-00*-of-00132.safetensors` names, `--link-engram` creates deterministic relative symlinks (for example `ngram_bf16_00_model-00102-of-00132.safetensors -> model-00102-of-00132.safetensors`) without overwriting existing regular files.

`check_checkpoint.py` validates the configuration, indexed files, vision keys, Engram layers and drafter format. With `--verify-checksums` (enabled by default in `install.sh`; pass `--skip-checksums` to omit hashing on repeat runs), it streams SHA-256 verification for every entry in `SHA256SUMS.txt` when present (add `--require-sha256sums` to require it) and always verifies the exact byte size and SHA-256 digest of all four pinned upstream Engram shards recorded in [ENGINE_PIN.json](../ENGINE_PIN.json).

**Alternate drafters** use the same Candidate B backbone and vision weights with matching DFly2.1 layers. To use `--drafter fp8` or `--drafter bf16`, place the complete corresponding consolidated snapshot in `$work/weights/fp8` or `$work/weights/bf16`. The installer validates those local tensors and checks the four pinned Engram shards unless `--skip-checksums` is set. The default HF package supplies only DFly6. To disable drafting on that package, use `--drafter off`.

## 5. Export the core

Create workspace-local core and disk prefix cache directories on your local NVMe SSD (never HDD or NAS) and write both under `[paths]`. See [the TOML example](../recipes/flare-config.example.toml) for server defaults.

```bash
mkdir -p "$work/cores" "$work/prefix_cache"
config="$work/cores/export-config.toml"
python3 -c 'import json,sys; print("[paths]\ncore_cache = " + json.dumps(sys.argv[1]) + "\nprefix_cache = " + json.dumps(sys.argv[2]))' \
  "$work/cores" "$work/prefix_cache" > "$config"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  uv run --directory "$runtime" --no-sync ignition export "$model" \
  --config "$config" --gpus "$device" --engram-storage disk --kv-cache-dtype fp8 \
  --speculative-method dfly21 --mtp-draft-tokens 3 2>&1 | tee "$work/export.log"
core=$(sed -n 's/^.*Exported cache entry:[[:space:]]*//p' "$work/export.log" | tail -n 1 | tr -d '\r')
test -n "$core" && test -e "$core" || exit 1
```

The recipe includes SigLIP2 by default. Adaptive DFly2.1 uses `confidence_head_with_lc`. Add `--two-stage-lm-head` for the optional TP1 shortlist. For plain decode replace both speculative options with `--no-mtp` and omit the draft flag at launch. Export prepares the native 1,048,576-token context. At serve time, `install.sh` defaults to `--kv-cache-limit memory` (or maps an explicit `--context N` to `--kv-cache-limit N` when `--kv-cache-limit` is unset).

## 6. Serve and smoke test

On **RTX PRO 6000 Blackwell** (no artificial `--memory-limit` cap):

```bash
"$flare" run "$core" --config "$config" --gpus "$device" \
  --host 127.0.0.1 --port 8000 --embedding-table-storage disk \
  --kv-cache-limit memory --prefix-cache-disk "$work/prefix_cache" \
  --mtp-draft-tokens 3
```

On **DGX Spark GB10** (121 GiB UMA), add `--memory-limit -16G` (default in `install.sh`, adjustable within `10-16 GiB`, e.g. `-10G` to `-16G`, to reserve headroom for the OS and NVMe Engram page cache and prevent host swap thrash at 1M context):

```bash
"$flare" run "$core" --config "$config" --gpus "$device" \
  --host 127.0.0.1 --port 8000 --embedding-table-storage disk \
  --kv-cache-limit memory --prefix-cache-disk "$work/prefix_cache" \
  --memory-limit -16G --mtp-draft-tokens 3
```

Optionally pass `--prefix-cache-memory 16G` on discrete-GPU hosts to add a host-RAM warm prefix cache tier, or omit `--prefix-cache-disk` (pass `--prefix-cache-disk off` to `install.sh`) if you want to disable disk prefix caching.

Use the exported cache entry for `flare run`. Keep the server running. In another shell at the kit root, inspect the model ID and send a short prompt.

```bash
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Hy4.1-Flash","messages":[{"role":"user","content":"Reply with OK."}],"reasoning_effort":"no_think","max_tokens":32}'
```

### Agentic coding harnesses and tool-calling smoke tests

The Hy frontend encodes `<tool_calls:opensource>` with `ToolParserKind::HY_V4_ARGUMENT_TAGS` (wire-11). Confirm a nested argument round trip and a local test image (SigLIP2) before qualifying a new build.

Two client details matter for coding harnesses:

1. **`reasoning_effort` vs `max_tokens`**: default `"high"` spends thinking tokens before emitting `tool_calls`. Use generous `max_tokens` (`>= 1024-2048`+) with `"reasoning_effort": "high"`, or set `"reasoning_effort": "no_think"` for fast low-budget (`256`-token) tool calls.
2. **OpenAI `strict: true` tool schemas**: every key in `parameters.properties` MUST appear in `parameters.required` (use nullable types such as `["string", "null"]` for optional params, or set `"strict": false`). Omitting a property from `required` under `strict: true` returns HTTP 400.

Fast low-budget tool call (`no_think` + `strict: true` with nullable optional param):

```bash
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Hy4.1-Flash",
    "reasoning_effort": "no_think",
    "max_tokens": 256,
    "messages": [{"role": "user", "content": "Read src/main.rs lines 1 to 20."}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "read_file",
        "description": "Read a file range.",
        "strict": true,
        "parameters": {
          "type": "object",
          "additionalProperties": false,
          "properties": {
            "path": {"type": "string"},
            "range": {"type": ["string", "null"]}
          },
          "required": ["path", "range"]
        }
      }
    }]
  }'
```

Deep-thinking tool call (`reasoning_effort: "high"` with generous `max_tokens` and `"strict": false` for optional params):

```bash
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Hy4.1-Flash",
    "reasoning_effort": "high",
    "max_tokens": 2048,
    "messages": [{"role": "user", "content": "Inspect Cargo.toml before proposing edits."}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "read_file",
        "description": "Read a file.",
        "strict": false,
        "parameters": {
          "type": "object",
          "properties": {
            "path": {"type": "string"},
            "range": {"type": "string"}
          },
          "required": ["path"]
        }
      }
    }]
  }'
```

## 7. Record an independent receipt

From the kit root, use the actual running runtime commit and [aktor.json](../aktor.json).

```bash
verify=(uvx --from git+https://github.com/aktor-lab/aktor-verify@v0.1.6 aktor-verify)
"${verify[@]}" --url http://127.0.0.1:8000/v1 --recipe ./aktor.json \
  --engine-version "$(git -C .hy41-flash/hyperflare-inference rev-parse --short=8 HEAD)" --yes
"${verify[@]}" --check receipt.json
```

Use the emitted receipt path if it differs. Exit 0 means the configured checks passed. Exit 1 indicates a tool error, 2 a sanity failure and 3 a result below a configured range. This staging manifest has no speed thresholds. Keep the original `receipt.json` and `receipt.png` together and report the separate [qualification results](../BENCHMARKS.md).
