# Manual setup and verification (v1.3.1)

[Serving kit](../README.md) · [Recipes](../recipes/README.md) · [Fidelity and memory](../BENCHMARKS.md)

**v1.3.1 Release** · Equal collaborators Lasse (@lasse_ai) and Niklas Lenz (@niklaslenz_ai)

## 1. Check the target

> [!IMPORTANT]
> **Blackwell-only & Local NVMe SSD**: Hy4.1-Flash EXL3 requires a Blackwell GPU (`sm_120` RTX PRO 6000 96 GB on x86-64, or `sm_121` DGX Spark GB10 121 GiB UMA on Arm64) with compute capability `>= 12.0` and CUDA Toolkit `13.0+`. Pre-Blackwell GPUs (`RTX 4090`, `3090`, `A100`, `H100`) and 16-32 GB consumer cards are unsupported. Run `./install.sh --check` before downloading ~212 GB.
>
> Place `$work` (`--dir`), the ~85 GB EXL3+DFly6 checkpoint, the ~127 GB (118.02 GiB) upstream BF16 SSD-Engram shards, exported core cache and disk prefix cache on a **local NVMe SSD** with at least `220 GiB` free. **Do NOT use HDD, NAS, or network mounts.**

The installer checks compute capability 12.0+, at least 88,000 MiB on the discrete profile or 121 GiB on Spark, CUDA Toolkit 13.0+, Git, Python 3, `uv`, Rust `cargo`, `nvcc`, `hf` and 220 GiB free. Budget extra local NVMe room for build products, exported cores and the disk prefix cache.

Start in the root of this kit. Use a single shell for the commands below. Select the same device for preflight, export and serving.

```bash
kit=$PWD
work="$kit/.hy41-flash"
device=0
./install.sh --dry-run --device "$device" --dir "$work"
./install.sh --check --device "$device" --dir "$work"
```

For the automated path run `./install.sh` or a [profile wrapper](../recipes/README.md). For a manual build continue below.

## 2. Clone public bases and apply verified v1.3.3 patches

Read [ENGINE_PIN.json](../ENGINE_PIN.json) and [patches/install-pins.json](../patches/install-pins.json) before cloning. Both upstream repositories are public; no private GitHub access is needed. Verify the bundled patch digests first, apply the five ordered engine patches plus the single target-architecture recipe patch, and confirm the exact `git write-tree` hashes. Never substitute an unverified branch tip.

Select `recipes_patch` and `recipes_tree` for your GPU:

- **RTX PRO 6000 Blackwell (`sm_120a`)**: `recipes_patch=recipes-rtx.patch`, `recipes_tree=4a951d01c2cf730e6fe43c57fbf313f2652281f6` (reconstructs `ea2b841d3071dff94b12c6b4e96a430f7b6323b7`)
- **DGX Spark GB10 (`sm_121a`)**: `recipes_patch=recipes-spark.patch`, `recipes_tree=c8cbeb37ae5b84096e177984e6cd2eb8996c0073` (reconstructs `23bb1a2d6338510cc67b3a4dbf08b7ec65ec8118`)

```bash
set -euo pipefail
mkdir -p "$work/cores" "$work/weights"
(cd "$kit/patches" && sha256sum -c SHA256SUMS)

# Set recipes_patch and recipes_tree for your target GPU (example below: RTX PRO 6000 sm_120a).
# For DGX Spark sm_121a, set:
#   recipes_patch=recipes-spark.patch
#   recipes_tree=c8cbeb37ae5b84096e177984e6cd2eb8996c0073
recipes_patch=recipes-rtx.patch
recipes_tree=4a951d01c2cf730e6fe43c57fbf313f2652281f6
runtime_tree=204c7db3041f84a7bb55d96fe6bd476d69658a5e

recipes="$work/hyperflare-recipes"
runtime="$work/hyperflare-inference"

git clone https://github.com/local-inference-lab/hyperflare-blackwell-recipes.git "$recipes"
git -C "$recipes" checkout --detach 50f7e6aa9b6c5182331c9f6e1479623bb8222491
git -C "$recipes" apply --index "$kit/patches/$recipes_patch"
test "$(git -C "$recipes" write-tree)" = "$recipes_tree"
git -C "$recipes" -c user.name='Hy4.1-Flash Installer' -c user.email='hy41-installer@localhost' \
  commit --no-gpg-sign -m 'Apply verified Hy4.1-Flash v1.3.3 patches'

git clone https://github.com/NVIDIA/hyperflare-inference.git "$runtime"
git -C "$runtime" checkout --detach bdf5b56842e610a28c72d32d6b3b3f5afd42b9be
git -C "$runtime" apply --index "$kit/patches/01-engine-hy-v4-parser.patch"
git -C "$runtime" apply --index "$kit/patches/02-engine-budget.patch"
git -C "$runtime" apply --index "$kit/patches/03-engine-lock.patch"
git -C "$runtime" apply --index "$kit/patches/04-engine-hy-v4-streaming-fix.patch"
git -C "$runtime" apply --index "$kit/patches/05-engine-hy-v4-dupkey-fix.patch"
test "$(git -C "$runtime" write-tree)" = "$runtime_tree"
git -C "$runtime" -c user.name='Hy4.1-Flash Installer' -c user.email='hy41-installer@localhost' \
  commit --no-gpg-sign -m 'Apply verified Hy4.1-Flash v1.3.3 patches'

test -f "$recipes/hyperflare_recipes/recipes/hy41_flash/recipe.py"
grep -q HY_V4_ARGUMENT_TAGS "$runtime/ignition/preparation/runtime_core_pb2.py"
git -C "$recipes" rev-parse 'HEAD^{tree}'
git -C "$runtime" rev-parse 'HEAD^{tree}'
```

For existing checkouts skip cloning and verify both `HEAD^{tree}` hashes (`$recipes_tree` and `$runtime_tree`). Record their full HEADs and trees alongside receipts.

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

**Alternate drafters** use the same Candidate B backbone and vision weights with matching DFly2.1 layers. To use `--drafter fp8` or `--drafter bf16`, place the complete corresponding consolidated snapshot in `$work/weights/fp8` or `$work/weights/bf16`. The installer validates those local tensors and checks the four pinned Engram shards unless `--skip-checksums` is set. The default HF package supplies only DFly6. To disable drafting on that package, use `--drafter off` (or pass `--mtp-draft-tokens 0` to `flare run` on a DFly2.1-exported core for plain M1 decode).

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

The recipe includes SigLIP2 by default. Adaptive DFly2.1 uses `confidence_head_with_lc`. Add `--two-stage-lm-head` for the optional TP1 shortlist. For plain decode replace both speculative options with `--no-mtp` (or pass `--mtp-draft-tokens 0` at `flare run` on a DFly2.1-exported core). Export prepares the native 1,048,576-token context and adaptive verification policy directly inside the core. At serve time, `install.sh` defaults to `--kv-cache-limit memory` on RTX PRO 6000 and `--kv-cache-limit auto` on DGX Spark (or maps an explicit `--context N` to `--kv-cache-limit N` when `--kv-cache-limit` is unset), and never passes `--context` or `--mtp-adaptive-verification` to `flare run`.

## 6. Serve and smoke test

Both platforms use `--gpus 0 --embedding-table-storage disk --mtp-draft-tokens 3` (use `--mtp-draft-tokens 0` for plain M1 decode on the same DFly2.1 core).

On **RTX PRO 6000 Blackwell** (no artificial `--memory-limit` cap, adds isolated `--prefix-cache-disk`):

```bash
"$flare" run "$core" --config "$config" --gpus "$device" \
  --host 127.0.0.1 --port 8000 --embedding-table-storage disk \
  --kv-cache-limit memory --prefix-cache-disk "$work/prefix_cache" \
  --mtp-draft-tokens 3
```

On **DGX Spark GB10** (121 GiB UMA), use the exact verified v1.1 flags (`--gpus 0 --embedding-table-storage disk --embedding-table-cache-size 512M --memory-limit -10G --kv-cache-limit auto --mtp-draft-tokens 3`, plus `--prefix-cache-disk "$work/prefix_cache"`). Explicitly omit `--context` and `--mtp-adaptive-verification` because the prepared core already provides both:

```bash
"$flare" run "$core" --config "$config" --gpus "$device" \
  --host 127.0.0.1 --port 8000 --embedding-table-storage disk \
  --embedding-table-cache-size 512M --kv-cache-limit auto \
  --prefix-cache-disk "$work/prefix_cache" \
  --memory-limit -10G --mtp-draft-tokens 3
```

Why `-10G` on DGX Spark: explicit `-10G` headroom qualifies `2,672,512` (`2.67M`, `21.6 GiB`, M1) and `2,653,312` (`2.65M`, `21.4 GiB`, d3) FP8 KV tokens covering the `1,048,576` context, with `12.9s` M1 / `12.4s` d3 startup, `111.90 GiB` M1 / `112.13 GiB` d3 sampled peak memory (`0.0 MiB` post-vision delta), and low process VmSwap peaks (`8.26 MiB` d3 / `36.39 MiB` M1; host paging `62,790` pages in / `10,349` pages out on d3 and `127,008` in / `0` out on M1).

Optionally pass `--prefix-cache-memory 16G` on discrete-GPU hosts to add a host-RAM warm prefix cache tier, or omit `--prefix-cache-disk` (pass `--prefix-cache-disk off` to `install.sh`) if you want to disable disk prefix caching.

Use the exported cache entry for `flare run`. Keep the server running. In another shell at the kit root, inspect the model ID and send a deterministic greedy smoke prompt (`temperature=0, top_k=1, top_p=1`; `seed=0` on RTX or `seed=42` on Spark; do not assume default-sampling parity when `top_k` is omitted):

```bash
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Hy4.1-Flash","messages":[{"role":"user","content":"Reply with OK."}],"reasoning_effort":"no_think","temperature":0,"top_k":1,"top_p":1,"seed":0,"max_tokens":32}'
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
    "temperature": 0,
    "top_k": 1,
    "top_p": 1,
    "seed": 0,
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
    "temperature": 0,
    "top_k": 1,
    "top_p": 1,
    "seed": 0,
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

Use the emitted receipt path if it differs. Exit 0 means the configured checks passed. Exit 1 indicates a tool error, 2 a sanity failure and 3 a result below a configured range. Keep the original `receipt.json` and `receipt.png` together and report the separate [qualification results](../BENCHMARKS.md).
