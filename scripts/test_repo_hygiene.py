#!/usr/bin/env python3
"""Offline gates for publication copy, profiles and banner assets."""

import json
import os
from pathlib import Path
import re
import shlex
import struct
import subprocess
import sys
import tomllib
from urllib.parse import unquote, urlsplit
import zlib

ROOT = Path(__file__).resolve().parents[1]
PENDING = "[PENDING FINAL QUALIFICATION RECEIPTS]"
passed = failed = 0


def check(label, action):
    global passed, failed
    try:
        action()
    except Exception as exc:
        failed += 1
        print(f"FAIL {label}: {exc}", file=sys.stderr)
    else:
        passed += 1
        print(f"PASS {label}")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def fields(obj, *keys):
    missing = set(keys).difference(obj)
    require(not missing, f"missing keys {sorted(missing)}")


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique)


def verify_pins():
    p = read_json("ENGINE_PIN.json")
    fields(p, "schema", "release_status", "target_repo", "authors", "model", "recipes",
           "runtime", "quant", "fidelity", "memory", "optional_offload_32gb", "live_speed")
    require(p["release_status"] == "STAGING", "review status at the release cut")
    for section, key, value in (
        ("model", "base_repo", "tencent/Hy4.1-flash"),
        ("model", "context", 1048576),
        ("recipes", "staging_branch", "feat/hy41-flash-exl3"),
        ("recipes", "base_commit", "01dd5807"),
        ("recipes", "public_branch", PENDING),
        ("recipes", "public_commit", PENDING),
        ("runtime", "staging_commit", "8d91a136"),
        ("runtime", "public_commit", PENDING),
        ("runtime", "wire_id", 11),
        ("runtime", "tool_parser", "HY_V4_ARGUMENT_TAGS"),
        ("quant", "repo", "aktor-lab/Hy4.1-Flash-EXL3-4.0bpw"),
        ("quant", "effective_bpw", 4.1821),
        ("quant", "consolidated_shards", 11),
        ("quant", "consolidated_bytes", 84983734986),
        ("quant", "hosts_engram_shards", False),
        ("quant", "engram_source", "tencent/Hy4.1-flash"),
        ("memory", "resident_stack_gib", 78.97),
        ("memory", "engram_vram_bytes", 0),
    ):
        require(p[section][key] == value, f"unexpected {section}.{key}")
    engram = p["model"]["engram"]
    require(engram.get("upstream_repo") == "tencent/Hy4.1-flash",
            "unexpected model.engram.upstream_repo")
    require(engram.get("upstream_revision") == "e08355106a4203e212bc512c809912a28d2509ff",
            "unexpected model.engram.upstream_revision")
    expected_shards = [
        {
            "layer_1based": 1,
            "layer_0based": 1,
            "ordinal": 0,
            "tensor_key": "model.layers.1.engram_layer.multi_head_embedding.embedding.weight",
            "filename": "model-00102-of-00132.safetensors",
            "legacy_alias": "ngram_bf16_00_model-00102-of-00132.safetensors",
            "size_bytes": 31678921112,
            "sha256": "eaa46c6446f4074bdc1ad58e7740579706231c0923e0ca5f0ea243af16dcbd1b",
        },
        {
            "layer_1based": 11,
            "layer_0based": 11,
            "ordinal": 1,
            "tensor_key": "model.layers.11.engram_layer.multi_head_embedding.embedding.weight",
            "filename": "model-00072-of-00132.safetensors",
            "legacy_alias": "ngram_bf16_01_model-00072-of-00132.safetensors",
            "size_bytes": 31679809688,
            "sha256": "41465ab1dcb2013f5cfd680391f80b64fc8c00912c36f2cfb382d1f9c62f1da0",
        },
        {
            "layer_1based": 21,
            "layer_0based": 21,
            "ordinal": 2,
            "tensor_key": "model.layers.21.engram_layer.multi_head_embedding.embedding.weight",
            "filename": "model-00040-of-00132.safetensors",
            "legacy_alias": "ngram_bf16_02_model-00040-of-00132.safetensors",
            "size_bytes": 31680784664,
            "sha256": "52cb7a7910fd1b2195404d08c51c091c2dfcf99828a92277684d0c7deb35936b",
        },
        {
            "layer_1based": 31,
            "layer_0based": 31,
            "ordinal": 3,
            "tensor_key": "model.layers.31.engram_layer.multi_head_embedding.embedding.weight",
            "filename": "model-00001-of-00132.safetensors",
            "legacy_alias": "ngram_bf16_03_model-00001-of-00132.safetensors",
            "size_bytes": 31681717016,
            "sha256": "b6d03dab94c06042dfd5a06389cb3465c91e545a2488b198b6c0f2a0a11a145a",
        },
    ]
    require(engram.get("upstream_shards") == expected_shards,
            "unexpected model.engram.upstream_shards")
    pro_mem = p["memory"]["pro6000"]
    require(pro_mem.get("kv_cache_limit") == "memory"
            and pro_mem.get("prefix_cache_disk") is True
            and pro_mem.get("shared_kv") is True,
            "unexpected memory.pro6000 defaults")
    spark_mem = p["memory"]["spark"]
    require(spark_mem.get("kv_cache_limit") == "memory"
            and spark_mem.get("prefix_cache_disk") is True
            and spark_mem.get("shared_kv") is True
            and spark_mem.get("default_memory_limit") == "-16G"
            and spark_mem.get("recommended_reserve_gib") == "10-16",
            "unexpected memory.spark defaults")
    offload = p["optional_offload_32gb"]
    fields(offload, "supported", "status", "description")
    require(offload["supported"] is False, "optional_offload_32gb must remain unsupported")
    require("NOT CURRENTLY SUPPORTED" in offload["status"], "offload status must mark unsupported")
    require(len(p["quant"]["overlays"]) == 4, "incomplete Candidate B overlays")
    fields(p["fidelity"], "heldout_240", "vision_200", "fresh_confirm_72")
    fresh = p["fidelity"]["fresh_confirm_72"]
    require(fresh["positions"] == 37556 and fresh["hyperflare"]["fp8_kv"]["candidate"] == .009726,
            "fresh FP8 receipt mismatch")
    for hardware in ("pro6000", "spark"):
        row = p["live_speed"][hardware]
        fields(row, "ms_per_round", "tau", "tokens_per_second", "concurrency", "prefill_tokens_per_second")
        require(set(row.values()) == {PENDING}, f"unqualified live results for {hardware}")


def verify_manifest():
    data = read_json("aktor.json")
    fields(data, "aktor_manifest", "recipe", "status", "tool_version", "model", "model_aliases",
           "engine", "quant", "variants", "thinking")
    pin = read_json("ENGINE_PIN.json")
    require(data["aktor_manifest"] == 1 and data["status"] == "STAGING", "unexpected manifest")
    require(data["engine"]["version"] == pin["runtime"]["staging_commit"], "runtime mismatch")
    require(pin["quant"]["repo"] in data["model_aliases"], "missing HF alias")
    require(data["quant"]["bpw"] == pin["quant"]["effective_bpw"], "wrong bpw")
    require({v["match"] for v in data["variants"]} == {"RTX PRO 6000", "GB10"}, "missing profile")


def collect_strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from collect_strings(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from collect_strings(item)


def verify_copy():
    d = read_json("assets/banner_data.json")
    pin = read_json("ENGINE_PIN.json")
    fields(d, "brand", "attribution", "title", "social", "hero", "hero_release_speeds")
    require(d["brand"] == "TENCENT HUNYUAN · HYPERFLARE EXL3", "wrong brand")
    require(d["attribution"] == " · ".join(pin["authors"]), "wrong credit")
    for section in ("social", "hero", "hero_release_speeds"):
        fields(d[section], "subtitle", "pill")
    fields(d["social"], "eyebrow", "cards")
    fields(d["hero"], "tiles", "pills")
    fields(d["hero_release_speeds"], "status", "tiles", "pills")
    require(len(d["social"]["cards"]) == 4, "expected 4 social cards")
    for item in d["social"]["cards"]:
        fields(item, "title", "detail")
    for section in ("hero", "hero_release_speeds"):
        require(len(d[section]["tiles"]) == 3, f"expected 3 tiles in {section}")
        for item in d[section]["tiles"]:
            fields(item, "title", "eyebrow", "meta", "detail")
    for section in ("social", "hero"):
        for text in collect_strings(d[section]):
            require(not re.search(r"\bKL\b|FP8 KV", text, re.IGNORECASE),
                    f"forbidden KL jargon in {section}: {text!r}")
    rel = d["hero_release_speeds"]
    require([t["eyebrow"] for t in rel["tiles"]] == ["DECODE + DFLY2.1", "CONCURRENCY", "PREFILL"],
            "unexpected hero_release_speeds tile eyebrows")
    require(rel["pills"] == ["PRO 6000", "DGX SPARK", "DFLY 2.1", "VISION", "TOOLS"],
            "unexpected hero_release_speeds pills")
    if pin["release_status"] == "STAGING":
        require(rel["status"] == PENDING, "hero_release_speeds status must stay pending in STAGING")
        for tile in rel["tiles"]:
            require("[PENDING]" in tile["title"] and "[PENDING]" in tile["detail"],
                    f"hero_release_speeds tile must keep [PENDING] in STAGING: {tile}")
        for text in collect_strings(rel):
            require(not re.search(r"\d+(?:[.,]\d+)?\s*tok/s", text, re.IGNORECASE),
                    f"fabricated tok/s in hero_release_speeds: {text!r}")


def verify_release_speeds_guard():
    pin = read_json("ENGINE_PIN.json")
    if pin["release_status"] != "STAGING":
        return
    result = subprocess.run(
        ["node", "scripts/render_banners.mjs", "--hero-mode", "release-speeds"],
        capture_output=True, text=True, timeout=30,
    )
    require(result.returncode != 0, "release-speeds mode must fail closed while [PENDING] remains")
    require("[PENDING]" in (result.stdout + result.stderr),
            "release-speeds guard error must explain [PENDING] placeholders")


def verify_profile(path):
    profile = read_json(path)
    fields(profile, "profile", "device", "arch", "sm", "tp", "model", "context", "kv_cache_dtype",
           "kv_cache_limit", "shared_kv", "prefix_cache", "prefix_cache_flag",
           "embedding_table_storage", "vision", "tool_parser", "wire_id", "drafter", "adaptive",
           "policy", "export_args", "run_args")
    require(profile["context"] == 1048576 and profile["kv_cache_dtype"] == "fp8", "KV settings")
    require(profile["kv_cache_limit"] == "memory" and profile["shared_kv"] is True, "shared KV defaults")
    require(profile["prefix_cache"] == "disk" and profile["prefix_cache_flag"] == "--prefix-cache-disk",
            "prefix cache defaults")
    require(profile["tp"] == 1 and profile["embedding_table_storage"] == "disk", "TP1 disk storage")
    require(profile["vision"] == "SigLIP2" and profile["tool_parser"] == "HY_V4_ARGUMENT_TAGS"
            and profile["wire_id"] == 11, "vision or tools")
    require(profile["adaptive"] is True and profile["drafter"] == "dfly6"
            and profile["policy"] == "confidence_head_with_lc", "adaptive DFly2.1")
    if profile["profile"] == "spark":
        require(profile.get("memory_limit") == "-16G"
                and profile.get("recommended_reserve_gib") == "10-16",
                "Spark unified memory reserve metadata")
    plan = subprocess.check_output(["./install.sh", "--dry-run", "--gpu", profile["profile"]],
                                   text=True)
    require(profile["model"] in plan, "model mismatch")
    require("tencent/Hy4.1-flash" in plan
            and "e08355106a4203e212bc512c809912a28d2509ff" in plan
            and "check_checkpoint.py" in plan,
            "upstream Engram download or checkpoint check missing from installer dry-run")
    for key, command in (("export_args", "ignition export"), ("run_args", "flare run")):
        line = next(s for s in plan.splitlines() if command in s)
        args = shlex.split(line)
        require(len(profile[key]) >= 6 and len(profile[key]) % 2 == 0, f"incomplete {key}")
        for flag, value in zip(profile[key][::2], profile[key][1::2]):
            require(args.count(flag) == 1 and args[args.index(flag) + 1] == value,
                    f"{flag} differs from installer")
        if command == "flare run":
            pflag = profile["prefix_cache_flag"]
            require(args.count(pflag) == 1 and args[args.index(pflag) + 1].endswith("/prefix_cache"),
                    f"{pflag} missing from installer dry-run")
            if profile["profile"] == "pro6000":
                require("--memory-limit" not in args, "pro6000 must not force --memory-limit")


def verify_toml():
    with open("recipes/flare-config.example.toml", "rb") as f:
        config = tomllib.load(f)
    require(config["defaults"]["embedding_table_storage"] == "disk", "Engram storage")
    require(config["memory"]["kv_cache_limit"] == "memory", "shared KV budget")
    require(config.get("paths", {}).get("prefix_cache") == "./.hy41-flash/prefix_cache",
            "local NVMe disk prefix cache path")


def verify_install_no_heredocs():
    text = Path("install.sh").read_text(encoding="utf-8")
    require("<<" not in text, "heredocs (<< / <<<) are forbidden in install.sh")


def verify_engram_docs():
    pin = read_json("ENGINE_PIN.json")
    rev = pin["model"]["engram"]["upstream_revision"]
    shards = [s["filename"] for s in pin["model"]["engram"]["upstream_shards"]]
    for doc in ("README.md", "docs/MANUAL_INSTALL.md"):
        text = Path(doc).read_text(encoding="utf-8")
        for needle in (
            "hf download aktor-lab/Hy4.1-Flash-EXL3-4.0bpw",
            "hf download tencent/Hy4.1-flash",
            rev,
            *shards,
            "check_checkpoint.py",
            "--link-engram",
            "--verify-checksums",
        ):
            require(needle in text, f"{doc} missing {needle!r}")
    recipes_doc = Path("recipes/README.md").read_text(encoding="utf-8")
    for needle in (
        "aktor-lab/Hy4.1-Flash-EXL3-4.0bpw",
        "tencent/Hy4.1-flash",
        rev,
        "check_checkpoint.py",
        "--skip-checksums",
    ):
        require(needle in recipes_doc, f"recipes/README.md missing {needle!r}")


def verify_text(text):
    forbidden = {
        "long dash": r"[\u2013\u2014]",
        "brand typo": r"HYUN(?:DAI|YUAN)",
        "private path": r"/(?:home/lasse|data/(?:hf|runs))\b",
        "private IP": r"\b(?:100\.\d{1,3}|192\.168)\.\d{1,3}\.\d{1,3}\b",
    }
    for reason, pattern in forbidden.items():
        hit = re.search(pattern, text, re.IGNORECASE)
        if hit:
            raise ValueError(f"{reason} on line {text.count(chr(10), 0, hit.start()) + 1}")


def verify_links(file, text):
    urls = re.findall(r"\]\(\s*<?([^\s)>]+)", text)
    urls += re.findall(r"""(?:href|src)=["']([^"']+)["']""", text)
    urls += re.findall(r"^\s*\[[^]]+\]:\s*<?([^\s>]+)", text, re.MULTILINE)
    for url in urls:
        target = urlsplit(url)
        if target.scheme or target.netloc or not target.path:
            continue
        path = (file.parent / unquote(target.path)).resolve()
        require(path.is_relative_to(ROOT) and path.exists(), f"broken link {url}")


def speed_table(path):
    rows = [line for line in Path(path).read_text().splitlines()
            if re.match(r"^\| (Decode|Latency|Tau|Concurrency|Prefill)\b", line)]
    require(len(rows) == 5, "incomplete qualification table")
    for row in rows:
        require([cell.strip() for cell in row.strip("|").split("|")[1:]] == [PENDING, PENDING],
                "live Hyperflare metrics must stay pending")


def verify_png(path):
    data = path.read_bytes()
    require(data.startswith(b"\x89PNG\r\n\x1a\n"), "bad PNG signature")
    offset, compressed = 8, bytearray()
    width, height, channels = 0, 0, 0
    while offset < len(data):
        size, kind = struct.unpack_from(">I4s", data, offset)
        end = offset + 8 + size
        body = data[offset+8:end]
        crc, = struct.unpack_from(">I", data, end)
        require(zlib.crc32(kind + body) == crc, f"bad {kind!r} CRC")
        offset = end + 4
        if kind == b"IHDR":
            width, height, bits, color, _, _, interlace = struct.unpack(">IIBBBBB", body)
            require((width, height) == (1280, 640), "expected 1280x640")
            if bits == 8 and interlace == 0:
                channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[color]
        elif kind == b"IDAT":
            compressed.extend(body)
        elif kind == b"IEND":
            break
    require(width and kind == b"IEND" and offset == len(data), "incomplete PNG")
    raw = zlib.decompress(compressed)
    require(raw and (not channels or len(raw) == height*(1 + width*channels)), "bad raster length")


def main():
    os.chdir(ROOT)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    names = subprocess.check_output(["git", "ls-files", "-co", "--exclude-standard", "-z"])
    paths = sorted(Path(os.fsdecode(f)) for f in names.split(b"\0") if f)
    for path in paths:
        if path.suffix in (".png", ".ttf"):
            continue
        check(f"text {path}", lambda: verify_text(path.read_text(encoding="utf-8")))
        if path.suffix == ".md":
            check(f"links {path}", lambda: verify_links(path, path.read_text(encoding="utf-8")))
        if path.suffix == ".json":
            check(f"JSON {path}", lambda: read_json(path))
    check("staging pins and receipts", verify_pins)
    check("aktor manifest", verify_manifest)
    check("banner copy", verify_copy)
    check("runtime TOML", verify_toml)
    check("install.sh zero heredocs", verify_install_no_heredocs)
    check("two-command Engram download docs", verify_engram_docs)
    profiles = set(Path("recipes").glob("*.json"))
    profiles.update(Path("recipes") / f for f in ["rtx-pro-6000-96gb.json", "dgx-spark-gb10-tp1.json"])
    for path in sorted(profiles):
        check(f"profile {path}", lambda: verify_profile(path))
    for file in ("README.md", "BENCHMARKS.md"):
        check(f"pending performance {file}", lambda: speed_table(file))
    pngs = set(Path("assets/candidates").rglob("*.png"))
    pngs.update(Path("assets") / name for name in [
        "preview-banner.png", "social-preview.png",
        "candidates/option_b_astra_max_hero_banner.png", "candidates/option_b_astra_max_social_preview.png"])
    for path in sorted(pngs):
        check(f"PNG {path}", lambda: verify_png(path))
    check("Chromium layout", lambda: subprocess.run(["node", "scripts/render_banners.mjs", "--check"],
                                                   check=True, timeout=90))
    check("release-speeds fail-closed guard", verify_release_speeds_guard)
    print(f"{passed} passed, {failed} failed")
    sys.exit(int(bool(failed)))


if __name__ == "__main__":
    main()
