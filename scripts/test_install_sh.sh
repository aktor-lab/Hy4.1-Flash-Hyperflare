#!/usr/bin/env bash
# Offline tests. The only tools invoked for GPU checks, builds and downloads
# are local fixtures, including during the end-to-end command handoff tests.
set -euo pipefail
export CUDA_VISIBLE_DEVICES=""
unset HY41_INSTALL_MOCK_GPU HY41_INSTALL_MOCK_ARCH HY41_INSTALL_MOCK_FREE_DISK_GB
cd "$(dirname "${BASH_SOURCE[0]}")/.."
repo_root=$PWD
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
for needle in '--memory-limit' '--kv-cache-limit' '--embedding-table-cache-size' \
    '--prefix-cache-disk' '--prefix-cache-memory' '--skip-checksums' 'CC >= 12.0' \
    'local NVMe' 'HDD' 'NAS' 'aktor-lab/Hy4.1-Flash-EXL3-4.0bpw' 'tencent/Hy4.1-flash' \
    'NVIDIA/hyperflare-inference' 'local-inference-lab/hyperflare-blackwell-recipes'; do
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
  nvidia-smi) echo "${TEST_GPU_ROW:-NVIDIA RTX PRO 6000 Blackwell Workstation Edition, 97887, 12.0}" ;;
  uname) echo "${TEST_ARCH:-x86_64}" ;;
  df) echo "mock 0 0 230686720 0% /" ;;
  git)
    printf "%s\n" "$*" >> "$HOME/git_calls.log"
    case "$1" in
      clone)
        url=$2
        dst=$3
        mkdir -p "$dst"
        if [[ $dst == */hyperflare-recipes ]]; then
          [[ $url == "https://github.com/local-inference-lab/hyperflare-blackwell-recipes.git" ]] || exit 85
          mkdir -p "$dst/hyperflare_recipes/recipes/hy41_flash"
          touch "$dst/hyperflare_recipes/recipes/hy41_flash/recipe.py"
          printf "%s\n" "recipes" > "$dst/.mock_kind"
        else
          [[ $url == "https://github.com/NVIDIA/hyperflare-inference.git" ]] || exit 86
          mkdir -p "$dst/ignition/preparation"
          echo HY_V4_ARGUMENT_TAGS > "$dst/ignition/preparation/runtime_core_pb2.py"
          printf "%s\n" "runtime" > "$dst/.mock_kind"
        fi ;;
      -C)
        dir=$2
        sub=$3
        kind=$(cat "$dir/.mock_kind" 2>/dev/null || echo unknown)
        case "$sub" in
          checkout) true ;;
          apply)
            patch_arg=${!#}
            printf "%s\n" "${patch_arg##*/}" >> "$dir/.applied_patches" ;;
          write-tree)
            if [[ $kind == recipes ]]; then
              if [[ -n ${TEST_RECIPES_WRITE_TREE:-} ]]; then
                echo "$TEST_RECIPES_WRITE_TREE"
              elif grep -qx "recipes-spark.patch" "$dir/.applied_patches" 2>/dev/null; then
                echo "c8cbeb37ae5b84096e177984e6cd2eb8996c0073"
              else
                echo "4a951d01c2cf730e6fe43c57fbf313f2652281f6"
              fi
            else
              echo "${TEST_RUNTIME_WRITE_TREE:-204c7db3041f84a7bb55d96fe6bd476d69658a5e}"
            fi ;;
          -c)
            # git -C <dir> -c user.name=... -c user.email=... commit ...
            if [[ $kind == recipes ]]; then
              if grep -qx "recipes-spark.patch" "$dir/.applied_patches" 2>/dev/null; then
                echo "c8cbeb37ae5b84096e177984e6cd2eb8996c0073" > "$dir/.head_tree"
              else
                echo "4a951d01c2cf730e6fe43c57fbf313f2652281f6" > "$dir/.head_tree"
              fi
            else
              echo "204c7db3041f84a7bb55d96fe6bd476d69658a5e" > "$dir/.head_tree"
            fi ;;
          rev-parse)
            arg=$4
            if [[ $arg == "HEAD^{tree}" ]]; then
              if [[ $kind == recipes ]]; then
                echo "${TEST_RECIPES_TREE:-$(cat "$dir/.head_tree")}"
              else
                echo "${TEST_RUNTIME_TREE:-$(cat "$dir/.head_tree")}"
              fi
            else
              echo "deadbeef00000000000000000000000000000000"
            fi ;;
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
  hf)
    printf "%s\n" "$*" >> "$HOME/hf_calls.log"
    if [[ $# == 4 && $1 == download && $2 == aktor-lab/Hy4.1-Flash-EXL3-4.0bpw && $3 == --local-dir ]]; then
      mkdir -p "$4"
      cp "${TEST_QUANT_SRC:-$HOME/quant_direct}/"* "$4/"
    elif [[ $# == 14 && $1 == download && $2 == tencent/Hy4.1-flash \
        && $3 == --revision && $4 == e08355106a4203e212bc512c809912a28d2509ff \
        && $5 == --include && $6 == model-00001-of-00132.safetensors \
        && $7 == --include && $8 == model-00040-of-00132.safetensors \
        && $9 == --include && ${10} == model-00072-of-00132.safetensors \
        && ${11} == --include && ${12} == model-00102-of-00132.safetensors \
        && ${13} == --local-dir ]]; then
      mkdir -p "${14}"
      cp "${TEST_ENGRAM_SRC:-$HOME/engram_good}/"* "${14}/"
    else
      echo "unexpected hf args: $*" >&2
      exit 91
    fi ;;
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
test_case 'check Spark default reserve -10G' ok 'Memory limit: -10G'
test_case 'check Spark default kv-cache-limit auto' ok 'kv-cache-limit auto'
test_case 'check Spark default embedding cache 512M' ok 'Embedding table cache: 512M'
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
  for needle in "$gpu" \
      'https://github.com/NVIDIA/hyperflare-inference.git' \
      'bdf5b56842e610a28c72d32d6b3b3f5afd42b9be' \
      '01-engine-hy-v4-parser.patch' \
      '02-engine-budget.patch' \
      '03-engine-lock.patch' \
      '04-engine-hy-v4-streaming-fix.patch' \
      '05-engine-hy-v4-dupkey-fix.patch' \
      '204c7db3041f84a7bb55d96fe6bd476d69658a5e' \
      'https://github.com/local-inference-lab/hyperflare-blackwell-recipes.git' \
      '50f7e6aa9b6c5182331c9f6e1479623bb8222491' \
      'hf download aktor-lab/Hy4.1-Flash-EXL3-4.0bpw' \
      'hf download tencent/Hy4.1-flash --revision e08355106a4203e212bc512c809912a28d2509ff' \
      '--include model-00001-of-00132.safetensors' \
      '--include model-00040-of-00132.safetensors' \
      '--include model-00072-of-00132.safetensors' \
      '--include model-00102-of-00132.safetensors' \
      'check_checkpoint.py' '--link-engram' '--verify-checksums' \
      '--gpus 0' '--engram-storage disk' \
      '--kv-cache-dtype fp8' '--speculative-method dfly21' '--mtp-draft-tokens 3' \
      'HY_V4_ARGUMENT_TAGS wire-11' 'SigLIP2 enabled' 'flare run <EXPORTED_CORE_DIR>' \
      '--embedding-table-storage disk' '--prefix-cache-disk' \
      'Prefix cache disk:' 'Memory limit:' 'CC >= 12.0' 'local NVMe' 'HDD' 'NAS'; do
    test_case "$gpu $needle" ok "$needle"
  done
  test_case "$gpu no private recipes repo" absent 'aktor-lab/hyperflare-recipes'
  test_case "$gpu no private recipes branch" absent 'feat/hy41-flash-exl3'
  test_case "$gpu vision" absent '--no-vision'
  test_case "$gpu adaptive" absent '--no-mtp-adaptive-verification'
  test_case "$gpu no --context flag" absent '--context'
  test_case "$gpu no --mtp-adaptive-verification flag" absent '--mtp-adaptive-verification'
  test_case "$gpu no filesystem changes" test ! -e "$tmp/not created"
  if [[ $gpu == spark ]]; then
    test_case 'spark arch recipe patch' ok 'recipes-spark.patch'
    test_case 'spark arch recipe tree' ok 'c8cbeb37ae5b84096e177984e6cd2eb8996c0073'
    test_case 'spark omits rtx patch' absent 'recipes-rtx.patch'
    test_case 'spark default memory reserve -10G' ok '--memory-limit -10G'
    test_case 'spark default kv-cache-limit auto' ok '--kv-cache-limit auto'
    test_case 'spark default embedding cache 512M' ok '--embedding-table-cache-size 512M'
    test_case 'spark default forbids -12G' absent '-12G'
    test_case 'spark default forbids -16G' absent '-16G'
  else
    test_case 'pro6000 arch recipe patch' ok 'recipes-rtx.patch'
    test_case 'pro6000 arch recipe tree' ok '4a951d01c2cf730e6fe43c57fbf313f2652281f6'
    test_case 'pro6000 omits spark patch' absent 'recipes-spark.patch'
    test_case 'pro6000 default kv-cache-limit memory' ok '--kv-cache-limit memory'
    test_case 'pro6000 no forced memory limit' absent '--memory-limit'
    test_case 'pro6000 no forced embedding cache size' absent '--embedding-table-cache-size'
  fi
done
capture ./install.sh --gpu pro6000 --dry-run --skip-checksums
test_case 'dry-run skip-checksums keeps link-engram' ok '--link-engram'
test_case 'dry-run skip-checksums omits verify-checksums' absent '--verify-checksums'
mock "$pro" x86_64 0 --dry-run
test_case 'detect PRO 6000' ok '| pro6000 |'
test_case 'detect PRO 6000 no forced memory limit' absent '--memory-limit'
mock "$spark" aarch64 0 --dry-run
test_case 'detect Spark' ok '| spark |'
test_case 'detect Spark default reserve -10G' ok '--memory-limit -10G'
test_case 'detect Spark default kv-cache-limit auto' ok '--kv-cache-limit auto'
test_case 'detect Spark default embedding cache 512M' ok '--embedding-table-cache-size 512M'
test_case 'detect Spark forbids --context' absent '--context'
test_case 'detect Spark forbids --mtp-adaptive-verification' absent '--mtp-adaptive-verification'
test_case 'detect Spark forbids -12G' absent '-12G'
mock 'RTX 4090,24564,8.9' x86_64 300 --dry-run
test_case 'reject 4090 in dry-run' rejected '78.97 GiB'
mock 'RTX 5090,32607,12.0' x86_64 300 --dry-run --gpu pro6000
test_case 'explicit profile cannot bypass mocked VRAM' rejected '78.97 GiB'
capture recipes/start-dgx-spark-tp1.sh --dry-run
test_case 'Spark wrapper default reserve -10G' ok '--memory-limit -10G'
test_case 'Spark wrapper default kv auto' ok '--kv-cache-limit auto'
test_case 'Spark wrapper default embedding cache 512M' ok '--embedding-table-cache-size 512M'
test_case 'Spark wrapper forbids --context' absent '--context'
test_case 'Spark wrapper forbids --mtp-adaptive-verification' absent '--mtp-adaptive-verification'
test_case 'Spark wrapper forbids -12G' absent '-12G'
capture recipes/start-dgx-spark-tp1.sh --dry-run --drafter off --memory-limit 96G --context 262144 --embedding-table-cache-size 0
test_case 'Spark wrapper overrides' ok '| spark |'
test_case 'no drafter' ok '--no-mtp'
test_case 'no draft flags' absent '--mtp-draft-tokens'
test_case 'budget override' ok '--memory-limit 96G'
test_case 'context override maps to kv-cache-limit' ok '--kv-cache-limit 262144'
test_case 'embedding-table-cache-size 0 accepted' ok '--embedding-table-cache-size 0'
capture recipes/start-rtx-pro-6000.sh --dry-run --device 2 --host localhost --port 8888 \
  --max-concurrency 4 --two-stage-lm-head --memory-limit -16G --kv-cache-limit 524288 \
  --prefix-cache-memory 16G --embedding-table-cache-size 1G
test_case 'RTX wrapper' ok '| pro6000 |'
test_case 'two-stage' ok '--two-stage-lm-head'
test_case 'device and binding' ok '--gpus 2 --host localhost --port 8888'
test_case 'concurrency' ok '--max-concurrency 4'
test_case 'reserve' ok '--memory-limit -16G'
test_case 'explicit kv-cache-limit integer' ok '--kv-cache-limit 524288'
test_case 'prefix cache memory tier' ok '--prefix-cache-memory 16G'
test_case 'explicit embedding cache size 1G' ok '--embedding-table-cache-size 1G'
capture ./install.sh --gpu pro6000 --dry-run --kv-cache-limit auto --prefix-cache-disk off
test_case 'explicit kv-cache-limit mode' ok '--kv-cache-limit auto'
test_case 'prefix cache disk off summary' ok 'Prefix cache disk: off'
test_case 'prefix cache disk off omits flag' absent '--prefix-cache-disk'
capture ./install.sh --gpu pro6000 --dry-run --kv-cache-limit bogus
test_case 'invalid kv-cache-limit rejected' rejected 'Invalid --kv-cache-limit'
capture ./install.sh --gpu pro6000 --dry-run --kv-cache-limit 0
test_case 'zero kv-cache-limit rejected' rejected 'Invalid --kv-cache-limit'
capture ./install.sh --gpu pro6000 --dry-run --embedding-table-cache-size -512M
test_case 'negative embedding-table-cache-size rejected' rejected 'Invalid --embedding-table-cache-size'
capture ./install.sh --gpu pro6000 --dry-run --embedding-table-cache-size bogus
test_case 'bogus embedding-table-cache-size rejected' rejected 'Invalid --embedding-table-cache-size'
capture ./install.sh --gpu pro6000 --dry-run --prefix-cache-memory -16G
test_case 'negative prefix-cache-memory rejected' rejected 'Invalid --prefix-cache-memory'
for fmt in fp8 bf16; do
  capture ./install.sh --dry-run --gpu pro6000 --drafter "$fmt"
  test_case "$fmt checkpoint" ok "/weights/$fmt"
  test_case "$fmt does not download dfly6" absent 'hf download'
  test_case "$fmt dry-run checks checkpoint" ok 'check_checkpoint.py'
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

# Build a temp repo copy with bundled patches + small mock ENGINE_PIN.json (real
# SHA-256 and byte sizes for small mock shards) so real patch SHA-256 and
# checkpoint checksum verification run end-to-end without any bypass env vars.
mkdir -p "$tmp/repo/scripts" "$tmp/repo/patches" "$tmp/quant_direct" "$tmp/quant_legacy" \
  "$tmp/engram_good" "$tmp/engram_bad_digest" "$tmp/core"
cp "$repo_root/install.sh" "$tmp/repo/install.sh"
cp "$repo_root/scripts/check_checkpoint.py" "$tmp/repo/scripts/check_checkpoint.py"
cp "$repo_root/patches/"* "$tmp/repo/patches/"
chmod +x "$tmp/repo/install.sh"

python3 -c '
import hashlib, json, pathlib, sys

repo_pin_path = pathlib.Path(sys.argv[1])
tmp = pathlib.Path(sys.argv[2])
pin = json.loads(repo_pin_path.read_text(encoding="utf-8"))

engram_good = tmp / "engram_good"
engram_bad = tmp / "engram_bad_digest"
quant_direct = tmp / "quant_direct"
quant_legacy = tmp / "quant_legacy"

for idx, spec in enumerate(pin["model"]["engram"]["upstream_shards"]):
    fname = spec["filename"]
    data = (f"MOCK-ENGRAM-SHARD-{idx}-{fname}\n" * 64).encode("utf-8")
    (engram_good / fname).write_bytes(data)
    bad = bytearray(data)
    bad[0] ^= 0xFF
    (engram_bad / fname).write_bytes(bytes(bad) if idx == 0 else data)
    spec["size_bytes"] = len(data)
    spec["sha256"] = hashlib.sha256(data).hexdigest()

(tmp / "repo" / "ENGINE_PIN.json").write_text(json.dumps(pin, indent=2) + "\n", encoding="utf-8")

cfg = dict(
    model_type="hy_v4_flash",
    vision_config={"encoder": "SigLIP2"},
    dfly_confidence_head_with_lc=True,
    dfly_num_hidden_layers=5,
    quantization_config=dict(quant_method="exl3", codebook="mul1", bits=4.1821, mtp_bits=6, ngram_bits=16),
)
quant_bytes = b"MOCK-EXL3-CONSOLIDATED-SHARD-01" * 16
quant_name = "model-00001-of-00011.safetensors"

def make_quant(dest, use_legacy):
    weights = {"vit.layers.0": quant_name}
    for i in range(5):
        weights[f"model.dfly_layers.{i}.mlp.down_proj.trellis"] = quant_name
    for spec in pin["model"]["engram"]["upstream_shards"]:
        weights[spec["tensor_key"]] = spec["legacy_alias"] if use_legacy else spec["filename"]
    (dest / quant_name).write_bytes(quant_bytes)
    cfg_path = dest / "config.json"
    idx_path = dest / "model.safetensors.index.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    idx_path.write_text(json.dumps({"weight_map": weights}), encoding="utf-8")
    sums = [
        f"{hashlib.sha256(cfg_path.read_bytes()).hexdigest()}  config.json",
        f"{hashlib.sha256(idx_path.read_bytes()).hexdigest()}  model.safetensors.index.json",
        f"{hashlib.sha256(quant_bytes).hexdigest()}  {quant_name}",
    ]
    for spec in pin["model"]["engram"]["upstream_shards"]:
        name = spec["legacy_alias"] if use_legacy else spec["filename"]
        digest = spec["sha256"]
        sums.append(f"{digest}  {name}")
    (dest / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")

make_quant(quant_direct, use_legacy=False)
make_quant(quant_legacy, use_legacy=True)
' "$repo_root/ENGINE_PIN.json" "$tmp"

mock_pin="$tmp/repo/ENGINE_PIN.json"

# Direct check_checkpoint.py unit tests covering both layouts and all checksum failure modes.
make_case_dir() {
  local dst=$1 src_quant=$2 src_engram=$3
  rm -rf -- "$dst"
  mkdir -p "$dst"
  cp "$src_quant/"* "$dst/"
  cp "$src_engram/"* "$dst/"
}

# 1. Direct upstream index -> passes with ZERO symlinks created.
make_case_dir "$tmp/case_direct" "$tmp/quant_direct" "$tmp/engram_good"
capture python3 scripts/check_checkpoint.py "$tmp/case_direct" dfly6 --link-engram --verify-checksums --pin "$mock_pin"
test_case 'direct upstream index passes with SHA256SUMS.txt' ok ''
test_case 'direct upstream index creates zero legacy symlinks' bash -c \
  'shopt -s nullglob; files=("$1"/ngram_bf16_*); (( ${#files[@]} == 0 ))' _ "$tmp/case_direct"

# 2. Legacy alias index -> --link-engram creates exact relative symlinks and passes with SHA256SUMS.txt.
make_case_dir "$tmp/case_legacy" "$tmp/quant_legacy" "$tmp/engram_good"
capture python3 scripts/check_checkpoint.py "$tmp/case_legacy" dfly6 --link-engram --verify-checksums --pin "$mock_pin"
test_case 'legacy alias index passes with SHA256SUMS.txt' ok ''
test_case 'legacy alias index creates exact relative symlinks' python3 -c '
import os, pathlib, sys
root = pathlib.Path(sys.argv[1])
expected = {
    "ngram_bf16_00_model-00102-of-00132.safetensors": "model-00102-of-00132.safetensors",
    "ngram_bf16_01_model-00072-of-00132.safetensors": "model-00072-of-00132.safetensors",
    "ngram_bf16_02_model-00040-of-00132.safetensors": "model-00040-of-00132.safetensors",
    "ngram_bf16_03_model-00001-of-00132.safetensors": "model-00001-of-00132.safetensors",
}
for alias, target in expected.items():
    p = root / alias
    assert p.is_symlink(), f"expected symlink {p}"
    assert os.readlink(p) == target, f"expected relative {target}, got {os.readlink(p)}"
' "$tmp/case_legacy"

# 3. Pre-bundled regular file at legacy_alias is NEVER overwritten by --link-engram.
make_case_dir "$tmp/case_prebundled" "$tmp/quant_legacy" "$tmp/engram_good"
rm -f "$tmp/case_prebundled/SHA256SUMS.txt"
cp "$tmp/engram_good/model-00102-of-00132.safetensors" \
   "$tmp/case_prebundled/ngram_bf16_00_model-00102-of-00132.safetensors"
capture python3 scripts/check_checkpoint.py "$tmp/case_prebundled" dfly6 --link-engram --verify-checksums --pin "$mock_pin"
test_case 'pre-bundled regular file passes link-engram' ok 'absent'
test_case 'pre-bundled regular file is never overwritten' test ! -L "$tmp/case_prebundled/ngram_bf16_00_model-00102-of-00132.safetensors"

# 4. Absent SHA256SUMS.txt -> passes by default with notice, fails with --require-sha256sums.
make_case_dir "$tmp/case_no_sums" "$tmp/quant_direct" "$tmp/engram_good"
rm -f "$tmp/case_no_sums/SHA256SUMS.txt"
capture python3 scripts/check_checkpoint.py "$tmp/case_no_sums" dfly6 --link-engram --verify-checksums --pin "$mock_pin"
test_case 'absent SHA256SUMS.txt passes with notice' ok 'SHA256SUMS.txt is absent'
capture python3 scripts/check_checkpoint.py "$tmp/case_no_sums" dfly6 --link-engram --verify-checksums --require-sha256sums --pin "$mock_pin"
test_case 'absent SHA256SUMS.txt rejected with --require-sha256sums' rejected 'missing required'

# 5. Corrupted upstream Engram shard digest (same size, flipped byte).
make_case_dir "$tmp/case_bad_digest" "$tmp/quant_direct" "$tmp/engram_bad_digest"
rm -f "$tmp/case_bad_digest/SHA256SUMS.txt"
capture python3 scripts/check_checkpoint.py "$tmp/case_bad_digest" dfly6 --link-engram --verify-checksums --pin "$mock_pin"
test_case 'corrupted upstream Engram digest fails' rejected 'Engram shard SHA-256 mismatch'

# 6. Wrong Engram shard size.
make_case_dir "$tmp/case_bad_size" "$tmp/quant_direct" "$tmp/engram_good"
rm -f "$tmp/case_bad_size/SHA256SUMS.txt"
printf 'X' >> "$tmp/case_bad_size/model-00072-of-00132.safetensors"
capture python3 scripts/check_checkpoint.py "$tmp/case_bad_size" dfly6 --link-engram --verify-checksums --pin "$mock_pin"
test_case 'wrong upstream Engram size fails' rejected 'Engram shard size mismatch'

# 7. Corrupted SHA256SUMS.txt entry.
make_case_dir "$tmp/case_bad_sums" "$tmp/quant_direct" "$tmp/engram_good"
python3 -c '
import pathlib, sys
p = pathlib.Path(sys.argv[1]) / "SHA256SUMS.txt"
lines = p.read_text().splitlines()
lines[0] = "0" * 64 + lines[0][64:]
p.write_text("\n".join(lines) + "\n")
' "$tmp/case_bad_sums"
capture python3 scripts/check_checkpoint.py "$tmp/case_bad_sums" dfly6 --link-engram --verify-checksums --pin "$mock_pin"
test_case 'corrupted SHA256SUMS.txt entry fails' rejected 'SHA-256 mismatch'

# 8. Missing file listed in SHA256SUMS.txt.
make_case_dir "$tmp/case_missing_sums" "$tmp/quant_direct" "$tmp/engram_good"
printf '%064d  does-not-exist.safetensors\n' 0 >> "$tmp/case_missing_sums/SHA256SUMS.txt"
capture python3 scripts/check_checkpoint.py "$tmp/case_missing_sums" dfly6 --link-engram --verify-checksums --pin "$mock_pin"
test_case 'missing file in SHA256SUMS.txt fails' rejected 'missing file listed in SHA256SUMS.txt'

# 9. Path traversal (../) in SHA256SUMS.txt.
make_case_dir "$tmp/case_traversal" "$tmp/quant_direct" "$tmp/engram_good"
printf '%064d  ../escaped.txt\n' 0 >> "$tmp/case_traversal/SHA256SUMS.txt"
capture python3 scripts/check_checkpoint.py "$tmp/case_traversal" dfly6 --link-engram --verify-checksums --pin "$mock_pin"
test_case 'path traversal in SHA256SUMS.txt fails' rejected 'path traversal rejected'

# 10. Unexpected / unsafe Engram path in weight_map rejected by --link-engram.
make_case_dir "$tmp/case_bad_engram_map" "$tmp/quant_direct" "$tmp/engram_good"
python3 -c '
import json, pathlib, sys
p = pathlib.Path(sys.argv[1]) / "model.safetensors.index.json"
idx = json.loads(p.read_text())
idx["weight_map"]["model.layers.1.engram_layer.multi_head_embedding.embedding.weight"] = "../evil.safetensors"
p.write_text(json.dumps(idx))
' "$tmp/case_bad_engram_map"
capture python3 scripts/check_checkpoint.py "$tmp/case_bad_engram_map" dfly6 --link-engram --pin "$mock_pin"
test_case 'unsafe Engram path in weight_map rejected' rejected 'unexpected or unsafe Engram path'

# End-to-end mock install.sh run (RTX PRO 6000) with real patch SHA-256 + tree checks + checksum verification.
work="$tmp/work space"
rm -f "$tmp/hf_calls.log" "$tmp/git_calls.log"
capture "$tmp/repo/install.sh" --dir "$work"
test_case 'simulated full export and serve (pro6000)' ok "served run $tmp/core"
test_case 'selected device and storage' ok '--gpus 0 --engram-storage disk'
test_case 'simulated pro6000 serves kv-cache-limit memory' ok '--kv-cache-limit memory'
test_case 'simulated pro6000 serves prefix-cache-disk' ok "--prefix-cache-disk $work/prefix_cache"
test_case 'simulated pro6000 creates prefix_cache dir' test -d "$work/prefix_cache"
test_case 'simulated pro6000 applies public bases + rtx patch + 5 ordered engine patches' python3 -c '
import pathlib, sys
calls = pathlib.Path(sys.argv[1]).read_text().splitlines()
joined = "\n".join(calls)
assert "clone https://github.com/local-inference-lab/hyperflare-blackwell-recipes.git" in joined, joined
assert "checkout --detach 50f7e6aa9b6c5182331c9f6e1479623bb8222491" in joined, joined
assert "recipes-rtx.patch" in joined and "recipes-spark.patch" not in joined, joined
assert "clone https://github.com/NVIDIA/hyperflare-inference.git" in joined, joined
assert "checkout --detach bdf5b56842e610a28c72d32d6b3b3f5afd42b9be" in joined, joined
expected_engine = [
    "01-engine-hy-v4-parser.patch",
    "02-engine-budget.patch",
    "03-engine-lock.patch",
    "04-engine-hy-v4-streaming-fix.patch",
    "05-engine-hy-v4-dupkey-fix.patch",
]
applied_engine = [
    line.rsplit("/", 1)[-1]
    for line in calls
    if " apply --index " in line and "/hyperflare-inference " in line
]
assert applied_engine == expected_engine, (applied_engine, expected_engine)
assert joined.count("write-tree") == 2, joined
' "$tmp/git_calls.log"
test_case 'simulated invokes both hf downloads (quant + upstream engram)' python3 -c '
import pathlib, sys
lines = pathlib.Path(sys.argv[1]).read_text().splitlines()
model_dir = sys.argv[2]
assert len(lines) == 2, lines
assert lines[0] == f"download aktor-lab/Hy4.1-Flash-EXL3-4.0bpw --local-dir {model_dir}", lines[0]
assert lines[1] == (
    "download tencent/Hy4.1-flash --revision e08355106a4203e212bc512c809912a28d2509ff "
    "--include model-00001-of-00132.safetensors "
    "--include model-00040-of-00132.safetensors "
    "--include model-00072-of-00132.safetensors "
    "--include model-00102-of-00132.safetensors "
    f"--local-dir {model_dir}"
), lines[1]
' "$tmp/hf_calls.log" "$work/weights/Hy4.1-Flash-EXL3-4.0bpw"
test_case 'simulated direct layout creates zero symlinks' bash -c \
  'shopt -s nullglob; files=("$1"/ngram_bf16_*); (( ${#files[@]} == 0 ))' _ "$work/weights/Hy4.1-Flash-EXL3-4.0bpw"
test_case 'simulated writes core_cache and prefix_cache to export-config.toml' python3 -c '
import sys, tomllib
cfg = tomllib.load(open(sys.argv[1], "rb"))
assert cfg["paths"]["core_cache"] == sys.argv[2], cfg
assert cfg["paths"]["prefix_cache"] == sys.argv[3], cfg
' "$work/cores/export-config.toml" "$work/cores" "$work/prefix_cache"
test_case 'model file never passed to flare' absent "served run $work/weights"

# End-to-end mock install.sh run (DGX Spark GB10, aarch64) verifying exact Spark flags & recipe patch.
work_spark="$tmp/work_spark"
rm -f "$tmp/hf_calls.log" "$tmp/git_calls.log"
capture env TEST_GPU_ROW="NVIDIA GB10, 124610, 12.1" TEST_ARCH=aarch64 \
  "$tmp/repo/install.sh" --dir "$work_spark"
test_case 'simulated full export and serve (spark)' ok "served run $tmp/core"
test_case 'simulated spark serves --embedding-table-storage disk' ok '--embedding-table-storage disk'
test_case 'simulated spark serves --embedding-table-cache-size 512M' ok '--embedding-table-cache-size 512M'
test_case 'simulated spark serves --kv-cache-limit auto' ok '--kv-cache-limit auto'
test_case 'simulated spark serves --memory-limit -10G' ok '--memory-limit -10G'
test_case 'simulated spark serves --mtp-draft-tokens 3' ok '--mtp-draft-tokens 3'
test_case 'simulated spark forbids --context' absent '--context'
test_case 'simulated spark forbids --mtp-adaptive-verification' absent '--mtp-adaptive-verification'
test_case 'simulated spark forbids -12G' absent '-12G'
test_case 'simulated spark applies recipes-spark.patch + 5 ordered engine patches' python3 -c '
import pathlib, sys
calls = pathlib.Path(sys.argv[1]).read_text().splitlines()
joined = "\n".join(calls)
assert "recipes-spark.patch" in joined and "recipes-rtx.patch" not in joined, joined
expected_engine = [
    "01-engine-hy-v4-parser.patch",
    "02-engine-budget.patch",
    "03-engine-lock.patch",
    "04-engine-hy-v4-streaming-fix.patch",
    "05-engine-hy-v4-dupkey-fix.patch",
]
applied_engine = [
    line.rsplit("/", 1)[-1]
    for line in calls
    if " apply --index " in line and "/hyperflare-inference " in line
]
assert applied_engine == expected_engine, (applied_engine, expected_engine)
' "$tmp/git_calls.log"

# Tampered or missing patch MUST be rejected by SHA-256 verification before git apply.
cp -r "$tmp/repo" "$tmp/repo_tampered_recipe"
printf '\n# tampered\n' >> "$tmp/repo_tampered_recipe/patches/recipes-rtx.patch"
capture "$tmp/repo_tampered_recipe/install.sh" --dir "$tmp/work_tampered_recipe" --export-only
test_case 'tampered recipe patch rejected' rejected 'Patch SHA-256 mismatch'

cp -r "$tmp/repo" "$tmp/repo_tampered_engine"
printf '\n# tampered\n' >> "$tmp/repo_tampered_engine/patches/02-engine-budget.patch"
capture "$tmp/repo_tampered_engine/install.sh" --dir "$tmp/work_tampered_engine" --export-only
test_case 'tampered engine patch rejected' rejected 'Patch SHA-256 mismatch'

cp -r "$tmp/repo" "$tmp/repo_tampered_patch04"
printf '\n# tampered\n' >> "$tmp/repo_tampered_patch04/patches/04-engine-hy-v4-streaming-fix.patch"
capture "$tmp/repo_tampered_patch04/install.sh" --dir "$tmp/work_tampered_patch04" --export-only
test_case 'tampered patch 04 rejected' rejected 'Patch SHA-256 mismatch'

cp -r "$tmp/repo" "$tmp/repo_missing_patch04"
rm -f "$tmp/repo_missing_patch04/patches/04-engine-hy-v4-streaming-fix.patch"
capture "$tmp/repo_missing_patch04/install.sh" --dir "$tmp/work_missing_patch04" --export-only
test_case 'missing patch 04 rejected' rejected 'Missing bundled patch'

cp -r "$tmp/repo" "$tmp/repo_tampered_patch05"
printf '\n# tampered\n' >> "$tmp/repo_tampered_patch05/patches/05-engine-hy-v4-dupkey-fix.patch"
capture "$tmp/repo_tampered_patch05/install.sh" --dir "$tmp/work_tampered_patch05" --export-only
test_case 'tampered patch 05 rejected' rejected 'Patch SHA-256 mismatch'

cp -r "$tmp/repo" "$tmp/repo_missing_patch05"
rm -f "$tmp/repo_missing_patch05/patches/05-engine-hy-v4-dupkey-fix.patch"
capture "$tmp/repo_missing_patch05/install.sh" --dir "$tmp/work_missing_patch05" --export-only
test_case 'missing patch 05 rejected' rejected 'Missing bundled patch'

# Mismatched git write-tree MUST be rejected on fresh clone.
capture env TEST_RECIPES_WRITE_TREE=badtree "$tmp/repo/install.sh" --dir "$tmp/work_bad_rec_tree" --export-only
test_case 'mismatched recipes write-tree rejected' rejected 'Recipes write-tree mismatch'
capture env TEST_RUNTIME_WRITE_TREE=badtree "$tmp/repo/install.sh" --dir "$tmp/work_bad_eng_tree" --export-only
test_case 'mismatched runtime write-tree rejected' rejected 'Runtime write-tree mismatch'

# Mismatched HEAD^{tree} on existing checkout MUST be rejected (e.g. wrong arch or unpatched).
capture env TEST_RECIPES_TREE=wrongtree "$tmp/repo/install.sh" --dir "$work" --export-only
test_case 'stale recipes tree rejected' rejected 'Expected recipes tree 4a951d01c2cf730e6fe43c57fbf313f2652281f6'
capture env TEST_RUNTIME_TREE=wrongtree "$tmp/repo/install.sh" --dir "$work" --export-only
test_case 'stale runtime tree rejected' rejected 'Expected runtime tree 204c7db3041f84a7bb55d96fe6bd476d69658a5e'

# Legacy alias end-to-end run through install.sh.
work_legacy="$tmp/work_legacy"
rm -f "$tmp/hf_calls.log"
capture env TEST_QUANT_SRC="$tmp/quant_legacy" "$tmp/repo/install.sh" --dir "$work_legacy" --export-only
test_case 'simulated legacy alias install export-only' ok 'Export complete'
test_case 'simulated legacy alias created relative symlink' python3 -c '
import os, pathlib, sys
p = pathlib.Path(sys.argv[1]) / "ngram_bf16_00_model-00102-of-00132.safetensors"
assert p.is_symlink() and os.readlink(p) == "model-00102-of-00132.safetensors"
' "$work_legacy/weights/Hy4.1-Flash-EXL3-4.0bpw"

# Corrupted upstream Engram shard fails live install.sh unless --skip-checksums is set.
work_bad="$tmp/work_bad"
capture env TEST_ENGRAM_SRC="$tmp/engram_bad_digest" "$tmp/repo/install.sh" --dir "$work_bad" --export-only
test_case 'live install rejects corrupted upstream Engram shard' rejected 'SHA-256 mismatch'
capture env TEST_ENGRAM_SRC="$tmp/engram_bad_digest" "$tmp/repo/install.sh" --dir "$work_bad" --export-only --skip-checksums
test_case 'live install --skip-checksums bypasses hash check' ok 'Export complete'

capture "$tmp/repo/install.sh" --dir "$work" --prefix-cache-disk off
test_case 'simulated prefix-cache-disk off omits serve flag' absent '--prefix-cache-disk'
test_case 'simulated prefix-cache-disk off omits TOML key' python3 -c '
import sys, tomllib
cfg = tomllib.load(open(sys.argv[1], "rb"))
assert cfg["paths"]["core_cache"] == sys.argv[2], cfg
assert "prefix_cache" not in cfg["paths"], cfg
' "$work/cores/export-config.toml" "$work/cores"
capture "$tmp/repo/install.sh" --dir "$work" --export-only --drafter off
test_case 'simulated export only' ok 'Export complete'
test_case 'no serving after export only' absent 'served run'
capture env TEST_BAD_EXPORT=1 "$tmp/repo/install.sh" --dir "$work"
test_case 'missing export receipt' rejected 'Missing exported core'
capture "$tmp/repo/install.sh" --dir "$work" --drafter fp8
test_case 'missing FP8 snapshot' rejected 'expected fp8 checkpoint'
capture python3 scripts/check_checkpoint.py "$tmp/case_direct" bf16 --pin "$mock_pin"
test_case 'DFly6 fails BF16 check' rejected 'missing bf16'

# Pre-bundled fp8 and bf16 snapshots (with real pinned Engram digests).
python3 -c '
import json, pathlib, shutil, struct, sys
quant_src, engram_src, dest = map(pathlib.Path, sys.argv[1:])
for fmt, dtype in (("fp8", "F8_E4M3"), ("bf16", "BF16")):
    snapshot = dest / fmt
    snapshot.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((quant_src / "config.json").read_text())
    cfg["quantization_config"]["mtp_bits"] = 8 if fmt == "fp8" else 16
    (snapshot / "config.json").write_text(json.dumps(cfg))
    index = json.loads((quant_src / "model.safetensors.index.json").read_text())
    weights = index["weight_map"]
    header = {}
    quant_shard = "model-00001-of-00011.safetensors"
    for i in range(5):
        mod = f"model.dfly_layers.{i}.mlp.down_proj"
        del weights[mod + ".trellis"]
        weights[mod + ".weight"] = quant_shard
        header[mod + ".weight"] = dict(dtype=dtype)
        if fmt == "fp8":
            weights[mod + ".weight_scale_inv"] = quant_shard
    raw = json.dumps(header).encode()
    (snapshot / quant_shard).write_bytes(struct.pack("<Q", len(raw)) + raw)
    for f in engram_src.iterdir():
        shutil.copy2(f, snapshot / f.name)
    (snapshot / "model.safetensors.index.json").write_text(json.dumps(index))
' "$tmp/quant_direct" "$tmp/engram_good" "$work/weights"
for fmt in fp8 bf16; do
  capture "$tmp/repo/install.sh" --dir "$work" --drafter "$fmt"
  test_case "simulated $fmt export" ok "ignition export $work/weights/$fmt"
  test_case "simulated $fmt launch" ok "served run $tmp/core"
done
printf '%d passed, %d failed\n' "$pass" "$fail"
((fail == 0))
