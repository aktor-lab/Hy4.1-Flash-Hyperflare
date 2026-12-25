#!/usr/bin/env bash
# Hy4.1-Flash staging kit by Lasse (@lasse_ai) and Niklas Lenz (@niklaslenz_ai).
set -euo pipefail

usage() {
  printf '%s\n' 'Usage: ./install.sh [options]

  --gpu pro6000|spark           Target profile (default: detect with nvidia-smi)
  --device IDX                  GPU index for detection, export and serving (0)
  --dry-run                     Print the plan only. No downloads or file changes
  --check                       Check hardware, tools and free disk only
  --export-only                 Stop after exporting the Helios core
  --drafter dfly6|fp8|bf16|off  DFly2.1 format (dfly6 by default)
  --context N                   Shared KV token target (default and cap: 1048576)
  --max-concurrency N           Override engine capacity
  --two-stage-lm-head           Enable TP1 two-stage speculative LM head
  --memory-limit SIZE           Serving budget or reserve, e.g. 96G or -16G
  --host HOST                   Bind address (127.0.0.1)
  --port PORT                   Bind port (8000)
  --dir PATH                    Workspace (default: .hy41-flash in this repo)
  --help                        Show this help

Candidate B includes DFly6. For fp8 or bf16, supply a matching consolidated
checkpoint at DIR/weights/fp8 or DIR/weights/bf16. See docs/MANUAL_INSTALL.md.
Both profiles use disk Engram, FP8 KV, SigLIP2 and HY_V4_ARGUMENT_TAGS (wire-11).'
}

fail() { printf 'Error: %s\n' "$*" >&2; exit 1; }
show() { printf '  %q' "$1"; shift; printf ' %q' "$@"; printf '\n'; }
root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
work=$root/.hy41-flash
gpu= device=0 drafter=dfly6 context=1048576 concurrency= memory=
host=127.0.0.1 port=8000
dry=0 check=0 export_only=0 two_stage=0
while (($#)); do
  case $1 in
    --help|-h) usage; exit 0 ;;
    --dry-run) dry=1 ;;
    --check) check=1 ;;
    --export-only) export_only=1 ;;
    --two-stage-lm-head) two_stage=1 ;;
    --gpu|--device|--drafter|--context|--max-concurrency|--memory-limit|--host|--port|--dir)
      [[ -n ${2:-} && $2 != --* ]] || fail "Missing value for $1"
      case $1 in
        --gpu) gpu=$2 ;;
        --device) device=$2 ;;
        --drafter) drafter=$2 ;;
        --context) context=$2 ;;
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
[[ -z $concurrency || $concurrency =~ ^[1-9][0-9]*$ ]] || fail 'Invalid --max-concurrency'
[[ -z $memory || $memory =~ ^-?[0-9]+([.][0-9]+)?([KMGT]i?B?)?$ ]] || fail 'Invalid --memory-limit'
[[ $work == /* ]] || work=$PWD/$work

# An explicit dry-run can be prepared on a CPU laptop. Real runs always
# inspect the selected device, even when the caller supplied a profile.
if (( !dry && !check )); then
  [[ -z ${HY41_INSTALL_MOCK_GPU-}${HY41_INSTALL_MOCK_ARCH-}${HY41_INSTALL_MOCK_FREE_DISK_GB-} ]] ||
    fail 'Mocks are restricted to --dry-run and --check'
fi
hardware_error() {
  fail "$*. The 78.97 GiB full resident stack requires Blackwell CC >= 12.0. Use RTX PRO 6000 (96 GB) or DGX Spark GB10 (121 GiB UMA)."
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

printf 'STAGING | %s | device %s | --drafter %s | --context %s\n' "$gpu" "$device" "$drafter" "$context"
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
    fail "Need at least 220 GiB free for EXL3 and 118.02 GiB SSD-Engram, found $free GiB. Choose another --dir."
  printf 'Preflight passed. %s GiB free.\n' "$free"
  if ((check)); then exit 0; fi
fi

# Read staging pins as data, never as shell commands.
pins=$(python3 -c '
import json, sys
p = json.load(open(sys.argv[1]))
r, e = p["recipes"], p["runtime"]
print(r["repo"], r["staging_branch"], r["base_commit"], e["repo"], e["staging_commit"], p["quant"]["repo"])
' "$root/ENGINE_PIN.json")
read -r recipes_repo branch base runtime_repo revision model_repo < <(printf '%s\n' "$pins")
recipes=$work/hyperflare-recipes
runtime=$work/hyperflare-inference
model=$work/weights/${model_repo##*/}
if [[ $drafter == fp8 || $drafter == bf16 ]]; then model=$work/weights/$drafter; fi
config=$work/cores/export-config.toml
flare=$runtime/flare-cli/target/release/flare
clone_recipes=(git clone --branch "$branch" "https://github.com/$recipes_repo.git" "$recipes")
clone_runtime=(git clone "https://github.com/$runtime_repo.git" "$runtime")
download=(hf download "$model_repo" --local-dir "$model")
# Resolve preparation dependencies from the pinned runtime. The recipe
# project otherwise pulls Ignition from a moving upstream branch.
sync_env=(uv sync --directory "$runtime" --python 3.12 --extra prepare)
install_recipes=(uv pip install --python "$runtime/.venv/bin/python" --no-deps --editable "$recipes")
build=(cargo build --locked --release --manifest-path "$runtime/flare-cli/Cargo.toml")
export_cmd=(env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  uv run --directory "$runtime" --no-sync ignition export "$model"
  --config "$config" --gpus "$device" --engram-storage disk --kv-cache-dtype fp8)
serve=(--gpus "$device" --host "$host" --port "$port"
  --embedding-table-storage disk --kv-cache-limit "$context" --config "$config")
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

printf 'Private recipe branch %s (base %s), runtime %s.\n' "$branch" "$base" "$revision"
printf 'SigLIP2 enabled | HY_V4_ARGUMENT_TAGS wire-11 | SSD-Engram on NVMe\n'
if ((dry)); then
  show "${clone_recipes[@]}"
  show "${clone_runtime[@]}"
  show git -C "$runtime" checkout --detach "$revision"
  show "${sync_env[@]}"
  show "${install_recipes[@]}"
  show "${build[@]}"
  if [[ $drafter == fp8 || $drafter == bf16 ]]; then
    printf '  Use local Candidate B checkpoint with %s DFly2.1 at %s\n' "$drafter" "$model"
  else
    show "${download[@]}"
  fi
  show "${export_cmd[@]}"
  if ((!export_only)); then
    printf '  %q run <EXPORTED_CORE_DIR>' "$flare"
    printf ' %q' "${serve[@]}"
    printf '\n'
  fi
  exit 0
fi

if [[ $drafter == fp8 || $drafter == bf16 ]]; then
  python3 "$root/scripts/check_checkpoint.py" "$model" "$drafter"
fi
mkdir -p "$work/weights" "$work/cores"
if [[ ! -e $recipes ]]; then "${clone_recipes[@]}"; fi
if [[ ! -e $runtime ]]; then
  "${clone_runtime[@]}"
  git -C "$runtime" checkout --detach "$revision" || fail "Staging runtime $revision is unavailable. See docs/MANUAL_INSTALL.md."
fi
[[ $(git -C "$recipes" branch --show-current) == "$branch" ]] || fail "Expected recipe branch $branch"
git -C "$recipes" merge-base --is-ancestor "$base" HEAD || fail "Recipes must descend from $base"
[[ -f $recipes/hyperflare_recipes/recipes/hy41_flash/recipe.py ]] || fail 'Missing staging Hy4.1 recipe'
[[ $(git -C "$runtime" rev-parse HEAD) == "$revision"* ]] || fail "Expected runtime $revision"
grep -q HY_V4_ARGUMENT_TAGS "$runtime/ignition/preparation/runtime_core_pb2.py" || fail 'Missing wire-11 tool parser'
printf 'Recipe HEAD %s, runtime HEAD %s\n' "$(git -C "$recipes" rev-parse HEAD)" "$(git -C "$runtime" rev-parse HEAD)"
"${sync_env[@]}"
"${install_recipes[@]}"
"${build[@]}"
if [[ $drafter == dfly6 || $drafter == off ]]; then
  "${download[@]}"
  python3 "$root/scripts/check_checkpoint.py" "$model" "$drafter"
fi
# Keep the core cache on the selected NVMe filesystem.
python3 -c '
import json, pathlib, sys
path, cache = map(pathlib.Path, sys.argv[1:])
path.write_text("[paths]\ncore_cache = " + json.dumps(str(cache), ensure_ascii=False) + "\n")
' "$config" "$work/cores"
log=$work/export.log
"${export_cmd[@]}" 2>&1 | tee "$log"
core=$(sed -n 's/^.*Exported cache entry:[[:space:]]*//p' "$log" | tail -n 1 | tr -d '\r')
[[ -n $core && ( -d $core || -f $core ) ]] || fail "Missing exported core. Inspect $log"
printf 'Export complete: %s\n' "$core"
if ((export_only)); then exit 0; fi
exec "$flare" run "$core" "${serve[@]}"
