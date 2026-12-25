"""Check a consolidated Candidate B snapshot before starting an expensive export."""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import struct
import sys

DEFAULT_PIN = Path(__file__).resolve().parents[1] / "ENGINE_PIN.json"
CHUNK_SIZE = 8 * 1024 * 1024
SHA256SUM_LINE = re.compile(r"^([0-9a-fA-F]{64}) [ *](.+)$")
ENGRAM_KEYS = tuple(
    f"model.layers.{layer}.engram_layer.multi_head_embedding.embedding.weight"
    for layer in (1, 11, 21, 31)
)


def require(condition, reason):
    if not condition:
        raise SystemExit(f"Checkpoint check failed: {reason}")


def is_plain_filename(name):
    return (
        isinstance(name, str)
        and bool(name)
        and "/" not in name
        and "\\" not in name
        and "\x00" not in name
        and name not in (".", "..")
        and PurePosixPath(name).name == name
    )


def validate_relpath(root, relpath, label):
    require(isinstance(relpath, str) and bool(relpath), f"empty path in {label}")
    require("\x00" not in relpath and "\\" not in relpath, f"unsafe path in {label}: {relpath!r}")
    require(not relpath.startswith("/") and not relpath.endswith("/"),
            f"unsafe path in {label}: {relpath!r}")
    pure = PurePosixPath(relpath)
    require(not pure.is_absolute() and bool(pure.parts) and ".." not in pure.parts,
            f"path traversal rejected in {label}: {relpath!r}")
    root_abs = os.path.abspath(root)
    candidate_abs = os.path.abspath(os.path.join(root_abs, relpath))
    require(
        os.path.commonpath([root_abs, candidate_abs]) == root_abs and candidate_abs != root_abs,
        f"path escapes checkpoint root in {label}: {relpath!r}",
    )
    return root / pure


def load_upstream_engram_specs(pin_path):
    require(pin_path.is_file(), f"missing pin file {pin_path}")
    pin = json.loads(pin_path.read_text(encoding="utf-8"))
    engram = pin.get("model", {}).get("engram", {})
    shards = engram.get("upstream_shards")
    require(isinstance(shards, list) and len(shards) == 4,
            f"expected 4 upstream_shards entries in {pin_path}")
    specs = []
    seen_keys = set()
    for entry in shards:
        require(isinstance(entry, dict), "invalid upstream_shards entry")
        key = entry.get("tensor_key")
        filename = entry.get("filename")
        legacy_alias = entry.get("legacy_alias")
        size_bytes = entry.get("size_bytes")
        digest = entry.get("sha256")
        require(key in ENGRAM_KEYS and key not in seen_keys, f"invalid Engram tensor_key {key!r}")
        require(is_plain_filename(filename), f"unsafe upstream filename {filename!r}")
        require(is_plain_filename(legacy_alias), f"unsafe legacy_alias {legacy_alias!r}")
        require(isinstance(size_bytes, int) and size_bytes > 0, f"invalid size_bytes for {filename}")
        require(isinstance(digest, str) and re.fullmatch(r"[0-9a-fA-F]{64}", digest),
                f"invalid sha256 for {filename}")
        seen_keys.add(key)
        specs.append({
            "tensor_key": key,
            "filename": filename,
            "legacy_alias": legacy_alias,
            "size_bytes": size_bytes,
            "sha256": digest.lower(),
        })
    require(len(seen_keys) == 4, "incomplete upstream_shards tensor_key set")
    return specs


def link_engram_shards(root, weights, specs):
    for spec in specs:
        key = spec["tensor_key"]
        filename = spec["filename"]
        legacy_alias = spec["legacy_alias"]
        mapped = weights.get(key)
        require(isinstance(mapped, str) and bool(mapped), f"missing weight_map entry for {key}")
        if mapped == filename:
            continue
        if mapped == legacy_alias:
            require(is_plain_filename(legacy_alias), f"unsafe legacy alias {legacy_alias!r}")
            alias_path = root / legacy_alias
            target_path = root / filename
            if alias_path.is_symlink():
                require(target_path.is_file(),
                        f"missing upstream Engram shard {filename} for symlink {legacy_alias}")
                if os.readlink(alias_path) != filename:
                    alias_path.unlink()
                    alias_path.symlink_to(filename)
            elif alias_path.exists():
                # Never overwrite an existing non-symlink regular file (e.g. pre-bundled snapshot).
                require(alias_path.is_file(), f"expected file at {legacy_alias}")
            else:
                require(target_path.is_file(),
                        f"missing upstream Engram shard {filename} for alias {legacy_alias}")
                alias_path.symlink_to(filename)
        else:
            require(False, f"unexpected or unsafe Engram path in weight_map for {key}: {mapped!r}")


def sha256_file(path, cache):
    real = os.path.realpath(path)
    if real in cache:
        return cache[real]
    hasher = hashlib.sha256()
    with Path(real).open("rb") as stream:
        while True:
            chunk = stream.read(CHUNK_SIZE)
            if not chunk:
                break
            hasher.update(chunk)
    digest = hasher.hexdigest()
    cache[real] = digest
    return digest


def verify_sha256sums(root, require_file, cache):
    sums_path = root / "SHA256SUMS.txt"
    if not sums_path.exists():
        require(not require_file, f"missing required {sums_path}")
        print(f"Notice: {sums_path} is absent; verifying pinned upstream Engram shards.")
        return
    require(sums_path.is_file(), f"expected regular file at {sums_path}")
    lines = sums_path.read_text(encoding="utf-8").splitlines()
    require(bool(lines), f"{sums_path} is empty")
    for lineno, line in enumerate(lines, start=1):
        match = SHA256SUM_LINE.fullmatch(line)
        require(match is not None, f"malformed SHA256SUMS.txt line {lineno}: {line!r}")
        expected_digest = match.group(1).lower()
        relpath = match.group(2)
        target = validate_relpath(root, relpath, f"SHA256SUMS.txt line {lineno}")
        require(target.is_file(), f"missing file listed in SHA256SUMS.txt: {relpath}")
        actual_digest = sha256_file(target, cache)
        require(
            actual_digest == expected_digest,
            f"SHA-256 mismatch for {relpath}: expected {expected_digest}, got {actual_digest}",
        )


def verify_pinned_engram_shards(root, weights, specs, cache):
    for spec in specs:
        filename = spec["filename"]
        key = spec["tensor_key"]
        upstream_path = root / filename
        if upstream_path.is_file():
            target = upstream_path
            label = filename
        else:
            mapped = weights.get(key)
            require(isinstance(mapped, str) and bool(mapped), f"missing weight_map entry for {key}")
            target = validate_relpath(root, mapped, f"weight_map[{key}]")
            require(target.is_file(), f"missing Engram shard {filename} (or {mapped})")
            label = mapped
        actual_size = target.stat().st_size
        expected_size = spec["size_bytes"]
        require(
            actual_size == expected_size,
            f"Engram shard size mismatch for {label}: expected {expected_size} bytes, got {actual_size}",
        )
        actual_digest = sha256_file(target, cache)
        expected_digest = spec["sha256"]
        require(
            actual_digest == expected_digest,
            f"Engram shard SHA-256 mismatch for {label}: expected {expected_digest}, got {actual_digest}",
        )


def check(root, drafter, link_engram=False, verify_checksums=False,
          pin_path=DEFAULT_PIN, require_sha256sums=False):
    require((root / "config.json").is_file(), f"expected {drafter} checkpoint in {root}")
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    quant = cfg.get("quantization_config", {})
    require(cfg.get("model_type") == "hy_v4_flash" and cfg.get("vision_config"),
            "expected Hy4.1 with vision")
    require(quant.get("quant_method") == "exl3" and quant.get("codebook") == "mul1"
            and quant.get("avg_bits", quant.get("bits")) == 4.1821,
            "expected Candidate B EXL3 MUL1")
    require(not (root / "hy41_overlays.json").exists(),
            "unexpected overlays on a consolidated model")
    index_path = root / "model.safetensors.index.json"
    require(index_path.is_file(), f"missing {index_path.name}")
    index_data = json.loads(index_path.read_text(encoding="utf-8"))
    weights = index_data.get("weight_map")
    require(isinstance(weights, dict), "invalid weight_map in model.safetensors.index.json")

    do_verify = verify_checksums or require_sha256sums
    specs = load_upstream_engram_specs(pin_path) if (link_engram or do_verify) else None
    if link_engram:
        link_engram_shards(root, weights, specs)

    for rel in set(weights.values()):
        shard_path = validate_relpath(root, rel, "model.safetensors.index.json")
        require(shard_path.is_file(), f"missing {rel}")
        require(shard_path.stat().st_size > 0, f"empty shard {rel}")
    require(any(k.startswith("vit.layers.") for k in weights), "missing SigLIP2 weights")
    engram_shards = []
    for key in ENGRAM_KEYS:
        mapped = weights.get(key)
        require(isinstance(mapped, str) and bool(mapped), f"missing Engram key {key}")
        shard_path = validate_relpath(root, mapped, f"weight_map[{key}]")
        require(shard_path.is_file(), f"missing Engram shard {mapped}")
        engram_shards.append(os.path.realpath(shard_path))
    require(len(set(engram_shards)) == 4 and quant.get("ngram_bits") == 16,
            "expected four BF16 Engram shards")

    if drafter != "off":
        require(cfg.get("dfly_confidence_head_with_lc") and cfg.get("dfly_num_hidden_layers") == 5,
                "expected adaptive DFly2.1 with logit correction")
        # Inspect representative tensors in all five layers. Never load the weights.
        headers = {}
        for layer in range(5):
            module = f"model.dfly_layers.{layer}.mlp.down_proj"
            if drafter == "dfly6":
                require(quant.get("mtp_bits") == 6 and module + ".trellis" in weights,
                        f"expected 6 bpw EXL3 in {module}")
                continue
            key = module + ".weight"
            require(key in weights, f"missing {drafter} {key}")
            shard = validate_relpath(root, weights[key], f"weight_map[{key}]")
            if shard not in headers:
                with shard.open("rb") as stream:
                    raw_len = stream.read(8)
                    require(len(raw_len) == 8, f"truncated safetensors header in {shard.name}")
                    size, = struct.unpack("<Q", raw_len)
                    require(size <= 100_000_000, "invalid safetensors header size")
                    headers[shard] = json.loads(stream.read(size))
            dtype = headers[shard][key]["dtype"]
            if drafter == "fp8":
                require(dtype.startswith("F8_") and module + ".weight_scale_inv" in weights,
                        f"expected BlockFP8 in {module}")
            else:
                require(dtype == "BF16", f"expected BF16 in {module}")

    if do_verify:
        sha_cache = {}
        verify_sha256sums(root, require_sha256sums, sha_cache)
        verify_pinned_engram_shards(root, weights, specs, sha_cache)


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description="Validate a consolidated Hy4.1-Flash Candidate B checkpoint."
    )
    parser.add_argument("checkpoint_dir", type=Path, help="Path to checkpoint directory")
    parser.add_argument("drafter", choices=("dfly6", "fp8", "bf16", "off"),
                        help="Expected DFly2.1 drafter format")
    parser.add_argument("--link-engram", action="store_true",
                        help="Create relative legacy ngram_bf16_0X_ symlinks if referenced by index")
    parser.add_argument("--verify-checksums", action="store_true",
                        help="Verify SHA256SUMS.txt (when present) and all 4 pinned upstream Engram shards")
    parser.add_argument("--pin", type=Path, default=DEFAULT_PIN,
                        help="Path to ENGINE_PIN.json (default: repo ENGINE_PIN.json)")
    parser.add_argument("--require-sha256sums", action="store_true",
                        help="Fail if SHA256SUMS.txt is absent (implies --verify-checksums)")
    return parser.parse_args(argv)


if __name__ == "__main__":
    try:
        args = parse_args(sys.argv[1:])
        check(
            args.checkpoint_dir,
            args.drafter,
            link_engram=args.link_engram,
            verify_checksums=args.verify_checksums,
            pin_path=args.pin,
            require_sha256sums=args.require_sha256sums,
        )
    except (OSError, KeyError, ValueError, struct.error) as error:
        sys.exit(f"Checkpoint check failed: {error}")
