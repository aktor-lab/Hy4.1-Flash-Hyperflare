#!/usr/bin/env bash
# Offline tests. The only tools invoked for GPU checks, builds and downloads
# are local fixtures, including during the end-to-end command handoff tests.
set -euo pipefail
export CUDA_VISIBLE_DEVICES=""
unset HY41_INSTALL_MOCK_GPU HY41_INSTALL_MOCK_ARCH HY41_INSTALL_MOCK_FREE_DISK_GB
cd "$(dirname "${BASH_SOURCE[0]}")/.."
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
export HOME=$tmp PATH="$tmp/bin:$PATH"
mkdir "$tmp/bin"
pass=0 fail=0
test_case() {
  local label=$1
  shift
  if "$@"; then
    printf 'PASS %s\n' "$label"
    pass=$((pass+1))
  else
    printf 'FAIL %s\n%s\n' "$label" "${out:-}" >&2
    fail=$((fail+1))
  fi
}
capture() {
  status=0
  out=$("$@" 2>&1) || status=$?
}
ok() { [[ $status == 0 && $out == *"$1"* ]]; }
rejected() { [[ $status != 0 && $out == *"$1"* ]]; }
absent() { [[ $out != *"$1"* ]]; }

for script in install.sh recipes/start-*.sh; do
  test_case "$script syntax" bash -n "$script"
  test_case "$script executable" test -x "$script"
done
capture ./install.sh --help
for needle in '--memory-limit' '--kv-cache-limit' '--prefix-cache-disk' \
    '--prefix-cache-memory' 'CC >= 12.0' 'local NVMe' 'HDD' 'NAS'; do
  test_case "help $needle" ok "$needle"
done

pro='NVIDIA RTX PRO 6000 Blackwell Workstation Edition,97887,12.0'
spark='NVIDIA GB10,124610,12.1'
mock() {
  local row=$1 arch=$2 free=$3
  shift 3
  capture env HY41_INSTALL_MOCK_GPU="$row" HY41_INSTALL_MOCK_ARCH="$arch" \
    HY41_INSTALL_MOCK_FREE_DISK_GB="$free" ./install.sh "$@"
}

# A single dispatch script makes accidental calls to real network and GPU
# tools impossible. The local fixture implements the narrow CLI used here.
printf '%s\n' '#!/usr/bin/env bash
set -eu
case ${0##*/} in
  nvcc) echo "Cuda compilation tools, release ${TEST_CUDA:-13.0}" ;;
  nvidia-smi) echo "NVIDIA RTX PRO 6000 Blackwell Workstation Edition, 97887, 12.0" ;;
  uname) echo x86_64 ;;
  df) echo "mock 0 0 230686720 0% /" ;;
  git)
    case "$1" in
      clone)
        dst=${!#}
        if [[ $dst == */hyperflare-recipes ]]; then
          mkdir -p "$dst/hyperflare_recipes/recipes/hy41_flash"
          touch "$dst/hyperflare_recipes/recipes/hy41_flash/recipe.py"
        else
          mkdir -p "$dst/ignition/preparation"
          echo HY_V4_ARGUMENT_TAGS > "$dst/ignition/preparation/runtime_core_pb2.py"
        fi ;;
      -C)
        case "$3" in
          branch) echo feat/hy41-flash-exl3 ;;
          rev-parse) echo "${TEST_RUNTIME:-8d91a136}" ;;
          checkout|merge-base) true ;;
          *) exit 88 ;;
        esac ;;
      *) exit 88 ;;
    esac ;;
  uv)
    if [[ $1 == run ]]; then
      [[ "$*" == *"ignition export "* ]] || exit 89
      echo "export $*"
      if [[ -z ${TEST_BAD_EXPORT:-} ]]; then echo "Exported cache entry: $HOME/core"; fi
    fi ;;
  cargo)
    dst="$(dirname "${!#}")/target/release"
    mkdir -p "$dst"
    ln -sf "$HOME/bin/fake" "$dst/flare" ;;
  hf) [[ $1 == download && $2 == aktor-lab/Hy4.1-Flash-EXL3-4.0bpw && $3 == --local-dir ]]
      mkdir -p "$4"
      cp "$HOME/model/"* "$4/" ;;
  flare) [[ $1 == run && $2 == "$HOME/core" ]]
         echo "served $*" ;;
  *) exit 90 ;;
esac' > "$tmp/bin/fake"
chmod +x "$tmp/bin/fake"
for tool in git uv cargo hf nvcc df nvidia-smi uname; do ln -s fake "$tmp/bin/$tool"; done

mock "$pro" x86_64 220 --check
test_case 'check minimum disk' ok 'Preflight passed'
for needle in 'CC >= 12.0' 'local NVMe' 'HDD' 'NAS' 'Prefix cache disk:' 'Memory limit: auto'; do
  test_case "check pro6000 $needle" ok "$needle"
done
mock "$spark" aarch64 250 --check
test_case 'check Spark' ok 'Preflight passed'
test_case 'check Spark default reserve' ok 'Memory limit: -16G'
mock "$pro" x86_64 219 --check
test_case 'low disk' rejected '220 GiB'
test_case 'low disk NVMe warning' rejected 'local NVMe'
mock 'RTX 4090,24564,8.9' x86_64 300 --check
test_case 'pre-Blackwell' rejected 'CC >= 12.0'
test_case 'pre-Blackwell footprint' rejected '78.97 GiB'
mock 'RTX 5090,32607,12.0' x86_64 300 --check
test_case 'low discrete VRAM' rejected '88000 MiB'
test_case 'low memory explanation' rejected '78.97 GiB'
mock 'NVIDIA GB10,123903,12.1' aarch64 300 --check
test_case 'insufficient UMA' rejected '121 GiB'
TEST_CUDA=12.9 mock "$pro" x86_64 220 --check
test_case 'old toolkit' rejected 'CUDA Toolkit >= 13.0'
mock "$pro" x86_64 220 --check --gpu spark
test_case 'wrong profile' rejected 'does not match'
mock "$pro" x86_64 220 --export-only
test_case 'test variables cannot bypass installation checks' rejected 'Mocks are restricted'

for gpu in pro6000 spark; do
  capture ./install.sh --gpu "$gpu" --dry-run --dir "$tmp/not created"
  for needle in "$gpu" 'feat/hy41-flash-exl3' '01dd5807' '8d91a136' \
      'hf download aktor-lab/Hy4.1-Flash-EXL3-4.0bpw' '--gpus 0' '--engram-storage disk' \
      '--kv-cache-dtype fp8' '--speculative-method dfly21' '--mtp-draft-tokens 3' \
      'HY_V4_ARGUMENT_TAGS wire-11' 'SigLIP2 enabled' 'flare run <EXPORTED_CORE_DIR>' \
      '--embedding-table-storage disk' '--kv-cache-limit memory' '--prefix-cache-disk' \
      'Prefix cache disk:' 'Memory limit:' 'CC >= 12.0' 'local NVMe' 'HDD' 'NAS'; do
    test_case "$gpu $needle" ok "$needle"
  done
  test_case "$gpu vision" absent '--no-vision'
  test_case "$gpu adaptive" absent '--no-mtp-adaptive-verification'
  test_case "$gpu no filesystem changes" test ! -e "$tmp/not created"
  if [[ $gpu == spark ]]; then
    test_case 'spark default memory reserve' ok '--memory-limit -16G'
  else
    test_case 'pro6000 no forced memory limit' absent '--memory-limit'
  fi
done
mock "$pro" x86_64 0 --dry-run
test_case 'detect PRO 6000' ok '| pro6000 |'
test_case 'detect PRO 6000 no forced memory limit' absent '--memory-limit'
mock "$spark" aarch64 0 --dry-run
test_case 'detect Spark' ok '| spark |'
test_case 'detect Spark default reserve' ok '--memory-limit -16G'
mock 'RTX 4090,24564,8.9' x86_64 300 --dry-run
test_case 'reject 4090 in dry-run' rejected '78.97 GiB'
mock 'RTX 5090,32607,12.0' x86_64 300 --dry-run --gpu pro6000
test_case 'explicit profile cannot bypass mocked VRAM' rejected '78.97 GiB'
capture recipes/start-dgx-spark-tp1.sh --dry-run --memory-limit -12G
test_case 'Spark reserve override -12G' ok '--memory-limit -12G'
test_case 'Spark reserve override replaces default' absent '--memory-limit -16G'
capture recipes/start-dgx-spark-tp1.sh --dry-run --drafter off --memory-limit 96G --context 262144
test_case 'Spark wrapper' ok '| spark |'
test_case 'no drafter' ok '--no-mtp'
test_case 'no draft flags' absent '--mtp-draft-tokens'
test_case 'budget override' ok '--memory-limit 96G'
test_case 'context override' ok '--kv-cache-limit 262144'
capture recipes/start-rtx-pro-6000.sh --dry-run --device 2 --host localhost --port 8888 \
  --max-concurrency 4 --two-stage-lm-head --memory-limit -16G --kv-cache-limit 524288 \
  --prefix-cache-memory 16G
test_case 'RTX wrapper' ok '| pro6000 |'
test_case 'two-stage' ok '--two-stage-lm-head'
test_case 'device and binding' ok '--gpus 2 --host localhost --port 8888'
test_case 'concurrency' ok '--max-concurrency 4'
test_case 'reserve' ok '--memory-limit -16G'
test_case 'explicit kv-cache-limit integer' ok '--kv-cache-limit 524288'
test_case 'prefix cache memory tier' ok '--prefix-cache-memory 16G'
capture ./install.sh --gpu pro6000 --dry-run --kv-cache-limit auto --prefix-cache-disk off
test_case 'explicit kv-cache-limit mode' ok '--kv-cache-limit auto'
test_case 'prefix cache disk off summary' ok 'Prefix cache disk: off'
test_case 'prefix cache disk off omits flag' absent '--prefix-cache-disk'
capture ./install.sh --gpu pro6000 --dry-run --kv-cache-limit bogus
test_case 'invalid kv-cache-limit rejected' rejected 'Invalid --kv-cache-limit'
capture ./install.sh --gpu pro6000 --dry-run --kv-cache-limit 0
test_case 'zero kv-cache-limit rejected' rejected 'Invalid --kv-cache-limit'
capture ./install.sh --gpu pro6000 --dry-run --prefix-cache-memory -16G
test_case 'negative prefix-cache-memory rejected' rejected 'Invalid --prefix-cache-memory'
for fmt in fp8 bf16; do
  capture ./install.sh --dry-run --gpu pro6000 --drafter "$fmt"
  test_case "$fmt checkpoint" ok "/weights/$fmt"
  test_case "$fmt does not download dfly6" absent 'hf download'
done
capture ./install.sh --gpu spark --dry-run --export-only
test_case 'export plan' ok 'ignition export'
test_case 'export only' absent 'flare run'
capture ./install.sh --gpu pro6000 --dry-run --drafter off --two-stage-lm-head
test_case 'two-stage requires drafting' rejected 'requires a drafter'
capture ./install.sh --dry-run --gpu pro6000 --context 1048577
test_case 'context ceiling' rejected 'Invalid --context'
capture ./install.sh --gpu
test_case 'missing argument' rejected 'Missing value'
capture ./install.sh --typo
test_case 'unknown flag' rejected 'Unknown option'

# Exercise the entire launch path in a temporary directory, including
# successful and failed pin checks, a stub HF snapshot and a core path.
mkdir "$tmp/model" "$tmp/core"
python3 -c '
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
cfg = dict(model_type="hy_v4_flash", vision_config={"encoder":"SigLIP2"},
           dfly_confidence_head_with_lc=True, dfly_num_hidden_layers=5,
           quantization_config=dict(quant_method="exl3", codebook="mul1", bits=4.1821, mtp_bits=6, ngram_bits=16))
m = {"vit.layers.0":"model"}
for i in range(5):
    m[f"model.dfly_layers.{i}.mlp.down_proj.trellis"] = "model"
for i in [1,11,21,31]:
    m[f"model.layers.{i}.engram_layer.multi_head_embedding.embedding.weight"] = str(i)
for shard in set(m.values()):
    (p / shard).touch()
(p / "config.json").write_text(json.dumps(cfg))
(p / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map=m)))
' "$tmp/model"
work="$tmp/work space"
capture ./install.sh --dir "$work"
test_case 'simulated full export and serve' ok "served run $tmp/core"
test_case 'selected device and storage' ok '--gpus 0 --engram-storage disk'
test_case 'simulated serves kv-cache-limit memory' ok '--kv-cache-limit memory'
test_case 'simulated serves prefix-cache-disk' ok "--prefix-cache-disk $work/prefix_cache"
test_case 'simulated creates prefix_cache dir' test -d "$work/prefix_cache"
test_case 'simulated writes core_cache and prefix_cache to export-config.toml' python3 -c '
import sys, tomllib
cfg = tomllib.load(open(sys.argv[1], "rb"))
assert cfg["paths"]["core_cache"] == sys.argv[2], cfg
assert cfg["paths"]["prefix_cache"] == sys.argv[3], cfg
' "$work/cores/export-config.toml" "$work/cores" "$work/prefix_cache"
test_case 'model file never passed to flare' absent "served run $work/weights"
capture ./install.sh --dir "$work" --prefix-cache-disk off
test_case 'simulated prefix-cache-disk off omits serve flag' absent '--prefix-cache-disk'
test_case 'simulated prefix-cache-disk off omits TOML key' python3 -c '
import sys, tomllib
cfg = tomllib.load(open(sys.argv[1], "rb"))
assert cfg["paths"]["core_cache"] == sys.argv[2], cfg
assert "prefix_cache" not in cfg["paths"], cfg
' "$work/cores/export-config.toml" "$work/cores"
capture ./install.sh --dir "$work" --export-only --drafter off
test_case 'simulated export only' ok 'Export complete'
test_case 'no serving after export only' absent 'served run'
capture env TEST_RUNTIME=bad ./install.sh --dir "$work"
test_case 'stale runtime' rejected 'Expected runtime 8d91a136'
capture env TEST_BAD_EXPORT=1 ./install.sh --dir "$work"
test_case 'missing export receipt' rejected 'Missing exported core'
capture ./install.sh --dir "$work" --drafter fp8
test_case 'missing FP8 snapshot' rejected 'expected fp8 checkpoint'
capture python3 scripts/check_checkpoint.py "$tmp/model" bf16
test_case 'DFly6 fails BF16 check' rejected 'missing bf16'
python3 -c '
import json, pathlib, struct, sys
source, dest = map(pathlib.Path,sys.argv[1:])
for fmt, dtype in (("fp8","F8_E4M3"), ("bf16","BF16")):
    snapshot = dest / fmt
    snapshot.mkdir()
    cfg = json.loads((source / "config.json").read_text())
    cfg["quantization_config"]["mtp_bits"] = 8 if fmt == "fp8" else 16
    (snapshot / "config.json").write_text(json.dumps(cfg))
    index = json.loads((source / "model.safetensors.index.json").read_text())
    weights = index["weight_map"]
    header = {}
    for i in range(5):
        mod = f"model.dfly_layers.{i}.mlp.down_proj"
        del weights[mod + ".trellis"]
        weights[mod + ".weight"] = "model"
        header[mod + ".weight"] = dict(dtype=dtype)
        if fmt == "fp8":
            weights[mod + ".weight_scale_inv"] = "model"
    raw = json.dumps(header).encode()
    for shard in set(weights.values()):
        (snapshot / shard).touch()
    (snapshot / "model").write_bytes(struct.pack("<Q", len(raw)) + raw)
    (snapshot / "model.safetensors.index.json").write_text(json.dumps(index))
' "$tmp/model" "$work/weights"
for fmt in fp8 bf16; do
  capture ./install.sh --dir "$work" --drafter "$fmt"
  test_case "simulated $fmt export" ok "ignition export $work/weights/$fmt"
  test_case "simulated $fmt launch" ok "served run $tmp/core"
done
printf '%d passed, %d failed\n' "$pass" "$fail"
((fail == 0))
