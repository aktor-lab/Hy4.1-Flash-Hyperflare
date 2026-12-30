#!/usr/bin/env bash
# Hy4.1-Flash Hyperflare v1.3.3 kit by Lasse (@lasse_ai) and Niklas Lenz (@niklaslenz_ai).
set -euo pipefail

usage() {
  printf '%s\n' 'Usage: ./install.sh [options]

Requirements (run --check first before downloading ~212 GB):
  - Blackwell-only GPU (sm_120 / sm_121, CC >= 12.0, CUDA >= 13.0):
    RTX PRO 6000 Blackwell (96 GB) or DGX Spark GB10 (121 GiB UMA).
    Pre-Blackwell GPUs and 16-32 GB cards are unsupported.
  - Local NVMe SSD with >= 220 GiB free (~85 GB EXL3+DFly6 from
    aktor-lab/Hy4.1-Flash-EXL3-4.0bpw + ~127 GB 4 upstream Engram shards
    from tencent/Hy4.1-flash, ~212 GB total). Do NOT place --dir, prefix
    cache, or the 127 GB SSD-Engram shards on HDD, NAS, or network mounts.

Options:
  --gpu pro6000|spark                 Target profile (default: detect with nvidia-smi)
  --device IDX                        GPU index for detection, export and serving (0)
  --dry-run                           Print the plan only. No downloads or file changes
  --check                             Check hardware, tools and free disk only
  --export-only                       Stop after exporting the Helios core
  --skip-checksums                    Skip SHA-256 verification of checkpoint and Engram shards
  --drafter dfly6|fp8|bf16|off        DFly2.1 format (dfly6 by default)
  --kv-cache-limit MODE|N             Shared FP8 KV budget: auto|memory|context|concurrency|N
                                      (default: memory on pro6000, auto on spark)
  --context N                         Explicit shared KV token override (1 to 1048576;
                                      maps to --kv-cache-limit N if unset)
  --embedding-table-cache-size SIZE   Host cache size for disk-backed Engram tables
                                      (0 or positive size, e.g. 512M; default on spark: 512M)
  --prefix-cache-disk DIR|off         Local NVMe disk prefix cache dir (default: DIR/prefix_cache)
  --prefix-cache-memory SIZE          Optional host-RAM warm prefix cache tier (e.g. 16G)
  --max-concurrency N                 Override engine capacity
  --two-stage-lm-head                 Enable TP1 two-stage speculative LM head
  --memory-limit SIZE                 Serving budget or reserve, e.g. 96G or -10G
                                      (default on DGX Spark: -10G; pro6000: no cap)
  --host HOST                         Bind address (127.0.0.1)
  --port PORT                         Bind port (8000)
  --dir PATH                          Local NVMe workspace (default: .hy41-flash in this repo)
  --help                              Show this help

Builds from public upstream bases (NVIDIA/hyperflare-inference and
local-inference-lab/hyperflare-blackwell-recipes) with verified bundled patches
in patches/ checked by SHA-256 and git write-tree.
Candidate B includes DFly6. For fp8 or bf16, supply a matching consolidated
checkpoint at DIR/weights/fp8 or DIR/weights/bf16. See docs/MANUAL_INSTALL.md.
Defaults ON: SigLIP2 vision, adaptive depth-3 DFly2.1, shared FP8 KV
(--kv-cache-limit memory on pro6000, auto on spark), local NVMe disk prefix
cache, 0 B VRAM SSD-Engram, and HY_V4_ARGUMENT_TAGS (wire-11).'
}

fail() { printf 'Error: %s\n' "$*" >&2; exit 1; }
show() { printf '  %q' "$1"; shift; printf ' %q' "$@"; printf '\n'; }

verify_patch_sha256() {
  local patch_path=$1 expected=$2
  python3 -c '
import hashlib, pathlib, sys
p = pathlib.Path(sys.argv[1])
expected = sys.argv[2].lower()
if not p.is_file():
    raise SystemExit(f"Missing bundled patch: {p}")
actual = hashlib.sha256(p.read_bytes()).hexdigest()
if actual != expected:
    raise SystemExit(f"Patch SHA-256 mismatch for {p.name}: expected {expected}, got {actual}")
' "$patch_path" "$expected" || fail "Patch integrity check failed for ${patch_path##*/}"
}

root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
work=$root/.hy41-flash
gpu= device=0 drafter=dfly6 context=1048576 context_set=0 kv_cache_limit=
embedding_table_cache_size=
concurrency= memory= prefix_cache_disk= prefix_cache_memory=
host=127.0.0.1 port=8000
dry=0 check=0 export_only=0 two_stage=0 skip_checksums=0
while (($#)); do
  case $1 in
    --help|-h) usage; exit 0 ;;
    --dry-run) dry=1 ;;
    --check) check=1 ;;
    --export-only) export_only=1 ;;
    --skip-checksums) skip_checksums=1 ;;
    --two-stage-lm-head) two_stage=1 ;;
    --gpu|--device|--drafter|--context|--kv-cache-limit|--embedding-table-cache-size|--prefix-cache-disk|--prefix-cache-memory|--max-concurrency|--memory-limit|--host|--port|--dir)
      [[ -n ${2:-} && $2 != --* ]] || fail "Missing value for $1"
      case $1 in
        --gpu) gpu=$2 ;;
        --device) device=$2 ;;
        --drafter) drafter=$2 ;;
        --context) context=$2; context_set=1 ;;
        --kv-cache-limit) kv_cache_limit=$2 ;;
        --embedding-table-cache-size) embedding_table_cache_size=$2 ;;
        --prefix-cache-disk) prefix_cache_disk=$2 ;;
        --prefix-cache-memory) prefix_cache_memory=$2 ;;
        --max-concurrency) concurrency=$2 ;;
        --memory-limit) memory=$2 ;;
        --host) host=$2 ;;
        --port) port=$2 ;;
        --dir) work=$2 ;;
      esac
      shift ;;
    *) fail "Unknown option $1. See --help." ;;
  esac
  shift
done
(( !check || (!dry && !export_only) )) || fail '--check is standalone'
[[ $gpu =~ ^(pro6000|spark)?$ ]] || fail 'Use --gpu pro6000 or --gpu spark'
[[ $drafter =~ ^(dfly6|fp8|bf16|off)$ ]] || fail 'Unknown --drafter'
[[ $drafter != off || $two_stage == 0 ]] || fail '--two-stage-lm-head requires a drafter'
[[ $device =~ ^[0-9]+$ ]] || fail 'Invalid --device'
[[ $port =~ ^[1-9][0-9]{0,4}$ && $port -le 65535 ]] || fail 'Invalid --port'
[[ $context =~ ^[1-9][0-9]{0,6}$ && $context -le 1048576 ]] || fail 'Invalid --context (1 to 1048576)'
[[ -z $kv_cache_limit || $kv_cache_limit =~ ^(auto|memory|context|concurrency|[1-9][0-9]*)$ ]] ||
  fail 'Invalid --kv-cache-limit (auto, memory, context, concurrency, or positive integer)'
[[ -z $embedding_table_cache_size || $embedding_table_cache_size =~ ^(0|([1-9][0-9]*([.][0-9]+)?|0[.][0-9]*[1-9][0-9]*)([KMGT]i?B?)?)$ ]] ||
  fail 'Invalid --embedding-table-cache-size (0 or positive size such as 512M)'
[[ -z $concurrency || $concurrency =~ ^[1-9][0-9]*$ ]] || fail 'Invalid --max-concurrency'
[[ -z $memory || $memory =~ ^-?[0-9]+([.][0-9]+)?([KMGT]i?B?)?$ ]] || fail 'Invalid --memory-limit'
[[ -z $prefix_cache_memory || $prefix_cache_memory =~ ^([1-9][0-9]*([.][0-9]+)?|0[.][0-9]*[1-9][0-9]*)([KMGT]i?B?)?$ ]] ||
  fail 'Invalid --prefix-cache-memory'
[[ $work == /* ]] || work=$PWD/$work
if [[ -z $prefix_cache_disk ]]; then
  prefix_cache_disk=$work/prefix_cache
elif [[ $prefix_cache_disk != off && $prefix_cache_disk != /* ]]; then
  prefix_cache_disk=$PWD/$prefix_cache_disk
fi

# An explicit dry-run can be prepared on a CPU laptop. Real runs always
# inspect the selected device, even when the caller supplied a profile.
if (( !dry && !check )); then
  [[ -z ${HY41_INSTALL_MOCK_GPU-}${HY41_INSTALL_MOCK_ARCH-}${HY41_INSTALL_MOCK_FREE_DISK_GB-} ]] ||
    fail 'Mocks are restricted to --dry-run and --check'
fi
hardware_error() {
  fail "$*. Blackwell-only (sm_120/sm_121, CC >= 12.0, CUDA >= 13.0): the 78.97 GiB full resident stack requires RTX PRO 6000 Blackwell (96 GB) or DGX Spark GB10 (121 GiB UMA). Pre-Blackwell GPUs and 16-32 GB cards are unsupported."
}
if [[ -z $gpu || -n ${HY41_INSTALL_MOCK_GPU:-} || $dry == 0 ]]; then
  arch=${HY41_INSTALL_MOCK_ARCH:-$(uname -m)}
  row=${HY41_INSTALL_MOCK_GPU:-}
  if [[ -z $row ]]; then
    row=$(nvidia-smi -i "$device" --query-gpu=name,memory.total,compute_cap --format=csv,noheader,nounits) ||
      fail "Cannot inspect device $device. Use --dry-run --gpu pro6000 or spark for an offline plan."
  fi
  IFS=, read -r name mib cc < <(printf '%s\n' "$row")
  cc=${cc//[[:space:]]/}
  mib=${mib//[[:space:]]/}
  mib=${mib%%.*}
  [[ $cc =~ ^[0-9]+[.][0-9]+$ && ${cc%%.*} -ge 12 ]] || hardware_error "$name has compute capability $cc"
  detected=pro6000
  minimum=88000
  if [[ $name == *GB10* || $name == *"DGX Spark"* ]]; then
    detected=spark
    minimum=$((121 * 1024))
    [[ $arch == aarch64 || $arch == arm64 ]] || hardware_error "Expected Arm64 for $name"
    # Integrated devices can report N/A for dedicated VRAM.
    if [[ $mib == *N/A* && -z ${HY41_INSTALL_MOCK_GPU:-} ]]; then
      mib=$(awk '/^MemTotal:/ {print int($2/1024)}' /proc/meminfo)
    fi
  fi
  [[ $mib =~ ^[0-9]+$ && $mib -ge $minimum ]] || hardware_error "$name has $mib MiB, need at least $minimum MiB"
  if [[ $detected == pro6000 ]]; then
    [[ $name == *"PRO 6000"* && $arch == x86_64 ]] || hardware_error "Unsupported device $name on $arch"
  fi
  [[ -z $gpu || $gpu == "$detected" ]] || hardware_error "--gpu $gpu does not match $name"
  gpu=$detected
  printf 'Detected %s (%s MiB, CC %s, %s)\n' "$name" "$mib" "$cc" "$arch"
fi

# Profile-aware defaults after GPU detection/selection.
if [[ $gpu == spark ]]; then
  if [[ -z $memory ]]; then memory=-10G; fi
  if [[ -z $embedding_table_cache_size ]]; then embedding_table_cache_size=512M; fi
  if [[ -z $kv_cache_limit ]]; then
    if ((context_set)); then kv_cache_limit=$context; else kv_cache_limit=auto; fi
  fi
else
  if [[ -z $kv_cache_limit ]]; then
    if ((context_set)); then kv_cache_limit=$context; else kv_cache_limit=memory; fi
  fi
fi

printf 'Hy4.1-Flash v1.3.3 | %s | device %s | drafter %s | context %s | kv-cache-limit %s\n' \
  "$gpu" "$device" "$drafter" "$context" "$kv_cache_limit"
printf 'Prefix cache disk: %s | Memory limit: %s%s%s\n' \
  "$prefix_cache_disk" "${memory:-auto (no cap)}" \
  "${embedding_table_cache_size:+ | Embedding table cache: $embedding_table_cache_size}" \
  "${prefix_cache_memory:+ | Prefix cache memory: $prefix_cache_memory}"
printf 'Hardware note: Blackwell-only (sm_120/sm_121, CC >= 12.0, CUDA >= 13.0). Keep --dir on a local NVMe SSD (>= 220 GiB free; never HDD, NAS, or network mounts for the 127 GB SSD-Engram shards).\n'
if (( !dry )); then
  for tool in git uv cargo nvcc hf python3; do
    command -v "$tool" >/dev/null || fail "Missing required tool: $tool"
  done
  cuda=$(nvcc --version)
  [[ $cuda =~ release[[:space:]]+([0-9]+)\.([0-9]+) && ${BASH_REMATCH[1]} -ge 13 ]] ||
    fail 'CUDA Toolkit >= 13.0 required. Check nvcc on PATH.'
  free=${HY41_INSTALL_MOCK_FREE_DISK_GB:-}
  if [[ -z $free ]]; then
    parent=$work
    while [[ ! -d $parent ]]; do parent=$(dirname "$parent"); done
    free=$(df -Pk -- "$parent" | awk 'END {print int($4/1048576)}')
  fi
  [[ $free =~ ^[0-9]+$ && $free -ge 220 ]] ||
    fail "Need at least 220 GiB free on a local NVMe SSD for EXL3 and 118.02 GiB (~127 GB) SSD-Engram (never HDD, NAS, or network mounts), found $free GiB. Choose another local NVMe --dir."
  printf 'Preflight passed. %s GiB free on target filesystem (ensure local NVMe SSD, not HDD or NAS).\n' "$free"
  if ((check)); then exit 0; fi
fi

# Read public base + patch pins from patches/install-pins.json and weight pins
# from ENGINE_PIN.json as data, never as shell commands.
arch_key=sm120a
if [[ $gpu == spark ]]; then arch_key=sm121a; fi
pins=$(python3 -c '
import json, sys
install_pins = json.load(open(sys.argv[1], encoding="utf-8"))
engine_pin = json.load(open(sys.argv[2], encoding="utf-8"))
arch_key = sys.argv[3]
eng = install_pins["engine"]
rec = install_pins["recipes"]
arch_rec = rec[arch_key]
sha = install_pins["sha256"]
eng_patches = eng["patches"]
if len(eng_patches) != 5:
    raise SystemExit("Expected 5 engine patches in patches/install-pins.json")
en = engine_pin["model"]["engram"]
shards = sorted(s["filename"] for s in en["upstream_shards"])
if len(shards) != 4:
    raise SystemExit("Expected 4 upstream Engram shards in ENGINE_PIN.json")
print(
    rec["repo"], rec["base"], arch_rec["patch"], sha[arch_rec["patch"]], arch_rec["tree"],
    eng["repo"], eng["base"], eng["tree"],
    eng_patches[0], sha[eng_patches[0]],
    eng_patches[1], sha[eng_patches[1]],
    eng_patches[2], sha[eng_patches[2]],
    eng_patches[3], sha[eng_patches[3]],
    eng_patches[4], sha[eng_patches[4]],
    engine_pin["quant"]["repo"], en["upstream_repo"], en["upstream_revision"],
    *shards,
)
' "$root/patches/install-pins.json" "$root/ENGINE_PIN.json" "$arch_key")
read -r recipes_repo recipes_base recipes_patch recipes_patch_sha recipes_tree \
  runtime_repo runtime_base runtime_tree \
  eng_patch_0 eng_patch_0_sha eng_patch_1 eng_patch_1_sha eng_patch_2 eng_patch_2_sha eng_patch_3 eng_patch_3_sha eng_patch_4 eng_patch_4_sha \
  model_repo engram_repo engram_revision \
  engram_s0 engram_s1 engram_s2 engram_s3 < <(printf '%s\n' "$pins")
engine_patches=("$eng_patch_0" "$eng_patch_1" "$eng_patch_2" "$eng_patch_3" "$eng_patch_4")
engine_patch_shas=("$eng_patch_0_sha" "$eng_patch_1_sha" "$eng_patch_2_sha" "$eng_patch_3_sha" "$eng_patch_4_sha")
engram_shards=("$engram_s0" "$engram_s1" "$engram_s2" "$engram_s3")
recipes=$work/hyperflare-recipes
runtime=$work/hyperflare-inference
model=$work/weights/${model_repo##*/}
if [[ $drafter == fp8 || $drafter == bf16 ]]; then model=$work/weights/$drafter; fi
config=$work/cores/export-config.toml
flare=$runtime/flare-cli/target/release/flare
clone_recipes=(git clone "$recipes_repo" "$recipes")
clone_runtime=(git clone "$runtime_repo" "$runtime")
download_quant=(hf download "$model_repo" --local-dir "$model")
download_engram=(hf download "$engram_repo" --revision "$engram_revision")
for shard in "${engram_shards[@]}"; do
  download_engram+=(--include "$shard")
done
download_engram+=(--local-dir "$model")
check_cmd=(python3 "$root/scripts/check_checkpoint.py" "$model" "$drafter" --link-engram --pin "$root/ENGINE_PIN.json")
if (( !skip_checksums )); then
  check_cmd+=(--verify-checksums)
fi
# Resolve preparation dependencies from the pinned runtime. The recipe
# project otherwise pulls Ignition from a moving upstream branch.
sync_env=(uv sync --directory "$runtime" --python 3.12 --extra prepare)
install_recipes=(uv pip install --python "$runtime/.venv/bin/python" --no-deps --editable "$recipes")
build=(cargo build --locked --release --manifest-path "$runtime/flare-cli/Cargo.toml")
export_cmd=(env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  uv run --directory "$runtime" --no-sync ignition export "$model"
  --config "$config" --gpus "$device" --engram-storage disk --kv-cache-dtype fp8)
serve=(--gpus "$device" --host "$host" --port "$port" --embedding-table-storage disk)
if [[ -n $embedding_table_cache_size ]]; then
  serve+=(--embedding-table-cache-size "$embedding_table_cache_size")
fi
serve+=(--kv-cache-limit "$kv_cache_limit" --config "$config")
if [[ $prefix_cache_disk != off ]]; then
  serve+=(--prefix-cache-disk "$prefix_cache_disk")
fi
if [[ -n $prefix_cache_memory ]]; then
  serve+=(--prefix-cache-memory "$prefix_cache_memory")
fi
if [[ $drafter == off ]]; then
  export_cmd+=(--no-mtp)
else
  export_cmd+=(--speculative-method dfly21 --mtp-draft-tokens 3)
  serve+=(--mtp-draft-tokens 3)
  if ((two_stage)); then export_cmd+=(--two-stage-lm-head); fi
fi
if [[ -n $concurrency ]]; then
  export_cmd+=(--max-concurrency "$concurrency")
  serve+=(--max-concurrency "$concurrency")
fi
if [[ -n $memory ]]; then serve+=(--memory-limit "$memory"); fi

printf 'Public recipes base %s + %s (tree %s).\n' "$recipes_base" "$recipes_patch" "$recipes_tree"
printf 'Public runtime base %s + 5 patches (tree %s).\n' "$runtime_base" "$runtime_tree"
printf 'SigLIP2 enabled | HY_V4_ARGUMENT_TAGS wire-11 | SSD-Engram on NVMe\n'
if ((dry)); then
  show "${clone_recipes[@]}"
  show git -C "$recipes" checkout --detach "$recipes_base"
  show git -C "$recipes" apply --index "$root/patches/$recipes_patch"
  show git -C "$recipes" write-tree
  show git -C "$recipes" -c user.name='Hy4.1-Flash Installer' -c user.email='hy41-installer@localhost' commit --no-gpg-sign -m 'Apply verified Hy4.1-Flash v1.3.3 patches'
  show "${clone_runtime[@]}"
  show git -C "$runtime" checkout --detach "$runtime_base"
  for patch in "${engine_patches[@]}"; do
    show git -C "$runtime" apply --index "$root/patches/$patch"
  done
  show git -C "$runtime" write-tree
  show git -C "$runtime" -c user.name='Hy4.1-Flash Installer' -c user.email='hy41-installer@localhost' commit --no-gpg-sign -m 'Apply verified Hy4.1-Flash v1.3.3 patches'
  show "${sync_env[@]}"
  show "${install_recipes[@]}"
  show "${build[@]}"
  if [[ $drafter == fp8 || $drafter == bf16 ]]; then
    printf '  Use local Candidate B checkpoint with %s DFly2.1 at %s\n' "$drafter" "$model"
  else
    show "${download_quant[@]}"
    show "${download_engram[@]}"
  fi
  show "${check_cmd[@]}"
  show "${export_cmd[@]}"
  if ((!export_only)); then
    printf '  %q run <EXPORTED_CORE_DIR>' "$flare"
    printf ' %q' "${serve[@]}"
    printf '\n'
  fi
  exit 0
fi

if [[ $drafter == fp8 || $drafter == bf16 ]]; then
  "${check_cmd[@]}"
fi
mkdir -p "$work/weights" "$work/cores"
if [[ $prefix_cache_disk != off ]]; then
  mkdir -p "$prefix_cache_disk"
fi
if [[ ! -e $recipes ]]; then
  verify_patch_sha256 "$root/patches/$recipes_patch" "$recipes_patch_sha"
  "${clone_recipes[@]}"
  git -C "$recipes" checkout --detach "$recipes_base" || fail "Public recipes base $recipes_base is unavailable."
  git -C "$recipes" apply --index "$root/patches/$recipes_patch" || fail "Failed applying $recipes_patch"
  got_recipes_tree=$(git -C "$recipes" write-tree)
  [[ $got_recipes_tree == "$recipes_tree" ]] ||
    fail "Recipes write-tree mismatch: expected $recipes_tree, got $got_recipes_tree"
  git -C "$recipes" -c user.name='Hy4.1-Flash Installer' -c user.email='hy41-installer@localhost' \
    commit --no-gpg-sign -m 'Apply verified Hy4.1-Flash v1.3.3 patches'
fi
if [[ ! -e $runtime ]]; then
  for i in 0 1 2 3 4; do
    verify_patch_sha256 "$root/patches/${engine_patches[$i]}" "${engine_patch_shas[$i]}"
  done
  "${clone_runtime[@]}"
  git -C "$runtime" checkout --detach "$runtime_base" || fail "Public runtime base $runtime_base is unavailable."
  for patch in "${engine_patches[@]}"; do
    git -C "$runtime" apply --index "$root/patches/$patch" || fail "Failed applying $patch"
  done
  got_runtime_tree=$(git -C "$runtime" write-tree)
  [[ $got_runtime_tree == "$runtime_tree" ]] ||
    fail "Runtime write-tree mismatch: expected $runtime_tree, got $got_runtime_tree"
  git -C "$runtime" -c user.name='Hy4.1-Flash Installer' -c user.email='hy41-installer@localhost' \
    commit --no-gpg-sign -m 'Apply verified Hy4.1-Flash v1.3.3 patches'
fi
actual_recipes_tree=$(git -C "$recipes" rev-parse 'HEAD^{tree}')
[[ $actual_recipes_tree == "$recipes_tree" ]] ||
  fail "Expected recipes tree $recipes_tree for $gpu ($arch_key), got $actual_recipes_tree"
actual_runtime_tree=$(git -C "$runtime" rev-parse 'HEAD^{tree}')
[[ $actual_runtime_tree == "$runtime_tree" ]] ||
  fail "Expected runtime tree $runtime_tree, got $actual_runtime_tree"
[[ -f $recipes/hyperflare_recipes/recipes/hy41_flash/recipe.py ]] || fail 'Missing Hy4.1 recipe'
grep -q HY_V4_ARGUMENT_TAGS "$runtime/ignition/preparation/runtime_core_pb2.py" || fail 'Missing wire-11 tool parser'
printf 'Recipes tree %s (HEAD %s), runtime tree %s (HEAD %s)\n' \
  "$actual_recipes_tree" "$(git -C "$recipes" rev-parse HEAD)" \
  "$actual_runtime_tree" "$(git -C "$runtime" rev-parse HEAD)"
"${sync_env[@]}"
"${install_recipes[@]}"
"${build[@]}"
if [[ $drafter == dfly6 || $drafter == off ]]; then
  "${download_quant[@]}"
  "${download_engram[@]}"
  "${check_cmd[@]}"
fi
# Keep the core cache and disk prefix cache on the selected local NVMe filesystem.
python3 -c '
import json, pathlib, sys
path = pathlib.Path(sys.argv[1])
core_cache = sys.argv[2]
prefix_cache = sys.argv[3]
lines = ["[paths]", "core_cache = " + json.dumps(core_cache, ensure_ascii=False)]
if prefix_cache != "off":
    lines.append("prefix_cache = " + json.dumps(prefix_cache, ensure_ascii=False))
path.write_text("\n".join(lines) + "\n", encoding="utf-8")
' "$config" "$work/cores" "$prefix_cache_disk"
log=$work/export.log
"${export_cmd[@]}" 2>&1 | tee "$log"
core=$(sed -n 's/^.*Exported cache entry:[[:space:]]*//p' "$log" | tail -n 1 | tr -d '\r')
[[ -n $core && ( -d $core || -f $core ) ]] || fail "Missing exported core. Inspect $log"
printf 'Export complete: %s\n' "$core"
if ((export_only)); then exit 0; fi
exec "$flare" run "$core" "${serve[@]}"
