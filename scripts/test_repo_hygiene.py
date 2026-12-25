#!/usr/bin/env python3
"""Offline gates for publication copy, patches, profiles and banner assets."""

import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import tomllib
from urllib.parse import unquote, urlsplit
import zlib

ROOT = Path(__file__).resolve().parents[1]
passed = failed = 0

PUBLIC_ENGINE_REPO = "https://github.com/NVIDIA/hyperflare-inference.git"
PUBLIC_ENGINE_BASE = "bdf5b56842e610a28c72d32d6b3b3f5afd42b9be"
PUBLIC_ENGINE_TREE = "2a7319eae2fc1818620746647c99707cf517172d"
PUBLIC_RECIPES_REPO = "https://github.com/local-inference-lab/hyperflare-blackwell-recipes.git"
PUBLIC_RECIPES_BASE = "50f7e6aa9b6c5182331c9f6e1479623bb8222491"
RTX_RECIPES_TREE = "6bc4c354af98c6bf2fc45f904bba04ec05d50b92"
SPARK_RECIPES_TREE = "7effe6562ee6c887ec80891920b1badbca58e3e8"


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


def verify_bundled_patches():
    install_pins = read_json("patches/install-pins.json")
    fields(install_pins, "engine", "recipes", "sha256")
    eng = install_pins["engine"]
    rec = install_pins["recipes"]
    sha_map = install_pins["sha256"]
    require(eng["repo"] == PUBLIC_ENGINE_REPO, "unexpected engine public repo")
    require(eng["base"] == PUBLIC_ENGINE_BASE, "unexpected engine base commit")
    require(eng["tree"] == PUBLIC_ENGINE_TREE, "unexpected engine tree")
    require(
        eng["patches"] == [
            "01-engine-hy-v4-parser.patch",
            "02-engine-budget.patch",
            "03-engine-lock.patch",
        ],
        "unexpected engine patch list",
    )
    require(rec["repo"] == PUBLIC_RECIPES_REPO, "unexpected recipes public repo")
    require(rec["base"] == PUBLIC_RECIPES_BASE, "unexpected recipes base commit")
    require(rec["sm120a"]["patch"] == "recipes-rtx.patch"
            and rec["sm120a"]["tree"] == RTX_RECIPES_TREE,
            "unexpected sm120a recipes pin")
    require(rec["sm121a"]["patch"] == "recipes-spark.patch"
            and rec["sm121a"]["tree"] == SPARK_RECIPES_TREE,
            "unexpected sm121a recipes pin")

    sums_lines = Path("patches/SHA256SUMS").read_text(encoding="utf-8").splitlines()
    sums_map = {}
    for line in sums_lines:
        m = re.fullmatch(r"([0-9a-f]{64})  (\S+)", line)
        require(m is not None, f"malformed patches/SHA256SUMS line: {line!r}")
        sums_map[m.group(2)] = m.group(1)
    require(sums_map == sha_map, "patches/SHA256SUMS disagrees with patches/install-pins.json")
    require(len(sha_map) == 5, "expected exactly 5 bundled patches")

    secret_re = re.compile(
        r"(?:ghp_|gho_|github_pat_|hf_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|"
        r"sk-[A-Za-z0-9]{20,}|BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY)"
    )
    forbidden_patch_patterns = {
        "private path": re.compile(r"/(?:home/lasse|data/|scratch/)", re.IGNORECASE),
        "private IP": re.compile(r"\b(?:100\.\d{1,3}|192\.168)\.\d{1,3}\.\d{1,3}\b"),
        "long dash": re.compile(r"[\u2013\u2014]"),
        "secret": secret_re,
    }
    for fname, expected_digest in sha_map.items():
        path = Path("patches") / fname
        require(path.is_file(), f"missing bundled patch {path}")
        raw = path.read_bytes()
        actual_digest = hashlib.sha256(raw).hexdigest()
        require(actual_digest == expected_digest,
                f"SHA-256 mismatch for {fname}: expected {expected_digest}, got {actual_digest}")
        text = raw.decode("utf-8")
        for label, pattern in forbidden_patch_patterns.items():
            hit = pattern.search(text)
            if hit:
                ln = text.count("\n", 0, hit.start()) + 1
                raise ValueError(f"{fname} contains {label} on line {ln}")


def verify_no_private_repo_urls():
    forbidden = ("aktor-lab/hyperflare-recipes", "feat/hy41-flash-exl3")
    targets = [
        Path("install.sh"),
        Path("ENGINE_PIN.json"),
        Path("README.md"),
        Path("BENCHMARKS.md"),
        Path("docs/MANUAL_INSTALL.md"),
        *sorted(Path("recipes").glob("*")),
    ]
    for path in targets:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        for needle in forbidden:
            require(needle not in text, f"forbidden private repo reference {needle!r} in {path}")


def verify_pins():
    p = read_json("ENGINE_PIN.json")
    install_pins = read_json("patches/install-pins.json")
    fields(p, "schema", "release_status", "target_repo", "authors", "model", "recipes",
           "runtime", "quant", "fidelity", "memory", "optional_offload_32gb", "live_speed")
    require(p["release_status"] == "STAGING", "review status at the release cut")
    for section, key, value in (
        ("model", "base_repo", "tencent/Hy4.1-flash"),
        ("model", "context", 1048576),
        ("recipes", "repo", install_pins["recipes"]["repo"]),
        ("recipes", "base_commit", install_pins["recipes"]["base"]),
        ("runtime", "repo", install_pins["engine"]["repo"]),
        ("runtime", "base_commit", install_pins["engine"]["base"]),
        ("runtime", "tree", install_pins["engine"]["tree"]),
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

    # Cross-check recipes and runtime patches against patches/install-pins.json.
    for arch_key in ("sm120a", "sm121a"):
        ep = p["recipes"][arch_key]
        ip = install_pins["recipes"][arch_key]
        require(ep["patch"] == ip["patch"], f"recipes.{arch_key}.patch mismatch")
        require(ep["patch_sha256"] == install_pins["sha256"][ip["patch"]],
                f"recipes.{arch_key}.patch_sha256 mismatch")
        require(ep["reconstructed_commit"] == ip["commit"],
                f"recipes.{arch_key}.reconstructed_commit mismatch")
        require(ep["tree"] == ip["tree"], f"recipes.{arch_key}.tree mismatch")
    require(
        [(x["file"], x["sha256"]) for x in p["runtime"]["patches"]]
        == [(f, install_pins["sha256"][f]) for f in install_pins["engine"]["patches"]],
        "runtime.patches disagree with patches/install-pins.json",
    )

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
            and pro_mem.get("shared_kv") is True
            and pro_mem.get("fp8_kv_tokens_allocated") == 1147008
            and pro_mem.get("kv_gib_allocated") == 9.6
            and pro_mem.get("sampled_vram_mib_m1") == 95049
            and pro_mem.get("sampled_vram_mib_d3") == 95089
            and pro_mem.get("sampled_vram_total_mib") == 97887
            and pro_mem.get("vram_measurement_kind") == "sampled_nvidia_smi"
            and pro_mem.get("host_vm_hwm_gib") == 5.841,
            "unexpected memory.pro6000 receipts")
    spark_mem = p["memory"]["spark"]
    require(spark_mem.get("kv_cache_limit") == "auto"
            and spark_mem.get("prefix_cache_disk") is True
            and spark_mem.get("shared_kv") is True
            and spark_mem.get("default_memory_limit") == "-10G"
            and spark_mem.get("embedding_table_cache_size") == "512M"
            and spark_mem.get("recommended_reserve_gib") == "10-16"
            and spark_mem.get("fp8_kv_tokens_allocated_m1") == 1211520
            and spark_mem.get("fp8_kv_tokens_allocated_d3") == 1144448
            and spark_mem.get("kv_gib_allocated_m1") == 9.85
            and spark_mem.get("kv_gib_allocated_d3") == 9.31
            and spark_mem.get("sampled_mem_used_gib_m1") == 112.07
            and spark_mem.get("sampled_mem_used_gib_d3") == 111.46
            and spark_mem.get("peak_proc_vmswap_mib_m1") == 1058.84
            and spark_mem.get("peak_proc_vmswap_mib_d3") == 1771.68
            and spark_mem.get("minus_12g_diagnostic_kv_tokens") == 917504,
            "unexpected memory.spark receipts")

    offload = p["optional_offload_32gb"]
    fields(offload, "supported", "status", "description")
    require(offload["supported"] is False, "optional_offload_32gb must remain unsupported")
    require("NOT CURRENTLY SUPPORTED" in offload["status"], "offload status must mark unsupported")
    require(len(p["quant"]["overlays"]) == 4, "incomplete Candidate B overlays")

    fields(p["fidelity"], "heldout_240", "vision_200", "fresh_confirm_72")
    fresh = p["fidelity"]["fresh_confirm_72"]
    require("heldout_240" not in fresh["overlap"],
            "fresh_confirm_72.overlap must not claim heldout_240: 0")
    require(fresh["overlap"]["calib_640_scored_span_24gram"] == 0
            and fresh["overlap"]["heldout_240_id_and_exact_hash"] == 0
            and fresh["overlap"]["heldout_240_scored_span_24gram_partial"] == 2
            and fresh["overlap"]["partial_overlap_ids"] == ["fresh0027", "fresh0042"],
            "fresh_confirm_72.overlap receipt mismatch")
    require(fresh["positions"] == 37556
            and fresh["hyperflare"]["fp8_kv"]["candidate"] == 0.009756
            and fresh["hyperflare"]["fp8_kv"]["top1_pct"] == 96.893
            and fresh["hyperflare"]["fp8_kv"]["core_sha256_prefix"] == "00705d84",
            "fresh 72-item Hyperflare FP8 receipt mismatch")
    sens = fresh["sensitivity_70_excl_partial_overlaps"]
    require(sens["items"] == 70
            and sens["positions"] == 35419
            and sens["excluded_ids"] == ["fresh0027", "fresh0042"]
            and sens["hyperflare_fp8_kv"]["candidate"] == 0.010183
            and sens["hyperflare_fp8_kv"]["top1_pct"] == 96.812,
            "70-item sensitivity receipt mismatch")
    spark_kl = fresh["spark_sm121a_kl"]
    require(spark_kl["status"] == "passed"
            and spark_kl["job_id"] == "job-142aef254b"
            and spark_kl["prior_anchor_4_07_excluded"] is True
            and spark_kl["kv_cache_dtype"] == "fp8"
            and spark_kl["summary_sha256"]
                == "58d065cbef234aff278ab554f3f4de43cbb165bd5cc0f2cdab75d34527431e55"
            and spark_kl["locked20"] == {
                "items": 20,
                "positions": 24237,
                "mean_kl": 0.004893,
                "mean_kl_exact": 0.0048934221,
                "top1_pct": 98.0278,
                "top1_matches": 23759,
                "receipt_sha256": "433d7652231a1e4230118b01a73eaf75425079f83e70b7535c326682eb1d8f8a",
            }
            and spark_kl["fresh_confirm_72"] == {
                "items": 72,
                "positions": 37556,
                "mean_kl": 0.009953,
                "mean_kl_exact": 0.0099525392,
                "top1_pct": 96.9752,
                "top1_matches": 36420,
                "receipt_sha256": "edce54c1514c72fec89c38141c8ea801cb2314bb846fab9a47d7656604671b39",
            }
            and spark_kl["sensitivity_70_excl_partial_overlaps"] == {
                "items": 70,
                "positions": 35419,
                "excluded_ids": ["fresh0027", "fresh0042"],
                "mean_kl": 0.010386,
                "mean_kl_exact": 0.01038561,
                "top1_pct": 96.9056,
                "top1_matches": 34323,
            },
            "Spark KL verified receipt mismatch")

    pro_speed = p["live_speed"]["pro6000"]
    require(pro_speed["ms_per_round"] == 14.277
            and pro_speed["tau"] == 1.8278
            and pro_speed["tokens_per_second"] == 128.02
            and pro_speed["concurrency"] == 185.2
            and pro_speed["prefill_tokens_per_second"] == 376.33
            and pro_speed["plain_m1"]["tokens_per_second"] == 103.07
            and pro_speed["plain_m1"]["ms_per_round"] == 9.702
            and pro_speed["plain_m1"]["concurrency_c16_wall_e2e"] == 182.12
            and pro_speed["plain_m1"]["prefill_tokens_per_second"] == 377.24
            and pro_speed["provenance"]["frozen_core_prefix"] == "00705d84",
            "RTX PRO 6000 live_speed receipt mismatch")

    spark_speed = p["live_speed"]["spark"]
    require(spark_speed["ms_per_round"] == 134.877
            and spark_speed["tau"] == 2.0753
            and spark_speed["tokens_per_second"] == 15.39
            and spark_speed["concurrency"] == 23.91
            and spark_speed["prefill_tokens_per_second"] == 53.8
            and spark_speed["plain_m1"]["tokens_per_second"] == 11.43
            and spark_speed["plain_m1"]["ms_per_round"] == 87.471
            and spark_speed["concurrency_wall_e2e"] == {
                "b2_m1": 14.47, "b2_d3": 14.13, "b4_m1": 24.97, "b4_d3": 23.91,
            }
            and spark_speed["acceptance"]["exact_output_ids"] == "4513/4513"
            and spark_speed["provenance"]["core_id"].startswith("21a9daca")
            and spark_speed["provenance"]["arm64_binary_sha256"].startswith("57a10840")
            and spark_speed["provenance"]["kl_status"] == "passed (job-142aef254b)"
            and spark_speed["provenance"]["kl_fresh72_fp8"] == 0.009953
            and spark_speed["provenance"]["kl_fresh70_sensitivity_fp8"] == 0.010386
            and spark_speed["provenance"]["kl_locked20_fp8"] == 0.004893
            and spark_speed["provenance"]["kl_fresh72_receipt_sha256"]
                == "edce54c1514c72fec89c38141c8ea801cb2314bb846fab9a47d7656604671b39"
            and spark_speed["provenance"]["kl_locked20_receipt_sha256"]
                == "433d7652231a1e4230118b01a73eaf75425079f83e70b7535c326682eb1d8f8a"
            and spark_speed["provenance"]["summary_sha256"]
                == "58d065cbef234aff278ab554f3f4de43cbb165bd5cc0f2cdab75d34527431e55",
            "DGX Spark live_speed receipt mismatch")


def verify_negative_claim_guards():
    docs = [
        Path("README.md"),
        Path("BENCHMARKS.md"),
        Path("docs/MANUAL_INSTALL.md"),
        Path("recipes/README.md"),
        Path("assets/banner_data.json"),
    ]
    for path in docs:
        text = path.read_text(encoding="utf-8")
        require(
            not re.search(
                r"zero overlap\w*\s+(?:with|vs)\s+(?:`?calib_640`?\s+and\s+)?`?heldout_240`?",
                text,
                re.IGNORECASE,
            ),
            f"forbidden zero-overlap heldout_240 claim in {path}",
        )
        require(not re.search(r"\b4\.076?\b", text),
                f"forbidden prior 4.07/4.076 Spark KL figure in {path}")
        for bad_conc in ("19.60", "19.75", "28.36", "29.50"):
            require(bad_conc not in text,
                    f"forbidden summed per-stream Spark concurrency {bad_conc} in {path}")

    for path in (Path("README.md"), Path("BENCHMARKS.md")):
        text = path.read_text(encoding="utf-8")
        for needle in ("0.009756", "96.893%", "0.010183", "96.812%", "fresh0027", "fresh0042",
                       "0.004893", "98.0278%", "0.009953", "96.9752%", "0.010386", "96.9056%"):
            require(needle in text, f"{path} missing required fidelity disclosure {needle!r}")
        require("[RUNNING: job-142aef254b]" not in text,
                f"{path} still contains stale [RUNNING: job-142aef254b] placeholder")
    benchmarks_text = Path("BENCHMARKS.md").read_text(encoding="utf-8")
    require("58d065cbef234aff278ab554f3f4de43cbb165bd5cc0f2cdab75d34527431e55" in benchmarks_text,
            "BENCHMARKS.md missing verified Spark summary SHA-256")

    pin_text = Path("ENGINE_PIN.json").read_text(encoding="utf-8")
    for bad_conc in ("19.60", "19.75", "28.36", "29.50"):
        require(bad_conc not in pin_text, f"forbidden Spark concurrency {bad_conc} in ENGINE_PIN.json")
    require(not re.search(r"\b4\.076?\b", pin_text),
            "forbidden 4.07/4.076 numeric KL reuse in ENGINE_PIN.json")


def verify_manifest():
    data = read_json("aktor.json")
    fields(data, "aktor_manifest", "recipe", "status", "tool_version", "model", "model_aliases",
           "engine", "quant", "variants", "thinking")
    pin = read_json("ENGINE_PIN.json")
    require(data["aktor_manifest"] == 1 and data["status"] == "STAGING", "unexpected manifest")
    require(pin["runtime"]["reconstructed_from_commit"].startswith(data["engine"]["version"]),
            "runtime mismatch")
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
    for section in ("social", "hero", "hero_release_speeds"):
        for text in collect_strings(d[section]):
            require(not re.search(r"\bKL\b|FP8 KV", text, re.IGNORECASE),
                    f"forbidden KL jargon in {section}: {text!r}")
    rel = d["hero_release_speeds"]
    require(rel["status"] == "QUALIFIED_LIVE_RC1",
            "hero_release_speeds.status must be QUALIFIED_LIVE_RC1")
    require(rel["pills"] == ["PRO 6000", "DGX SPARK", "DFLY 2.1", "VISION", "TOOLS"],
            "unexpected hero_release_speeds pills")
    expected_tiles = [
        {
            "eyebrow": "DECODE + DFLY2.1",
            "title": "128.02 tok/s",
            "meta": "5-domain mean, PRO 6000",
            "detail": "DGX Spark 15.39 tok/s",
        },
        {
            "eyebrow": "CONCURRENCY",
            "title": "185.20 tok/s",
            "meta": "c=16 wall e2e, PRO 6000",
            "detail": "DGX Spark 23.91 tok/s",
        },
        {
            "eyebrow": "PREFILL",
            "title": "376.33 tok/s",
            "meta": "Uncached / TTFT, PRO 6000",
            "detail": "DGX Spark 53.8 tok/s",
        },
    ]
    require(rel["tiles"] == expected_tiles,
            f"unexpected hero_release_speeds tiles: {rel['tiles']}")


def verify_release_speeds_guard():
    # Regression-test render_banners.mjs fail-closed guard using an isolated temp copy
    # with [PENDING] injected into hero_release_speeds.
    with tempfile.TemporaryDirectory(prefix="hy41-guard-") as tmpdir:
        tmp = Path(tmpdir)
        (tmp / "scripts").mkdir()
        (tmp / "assets").mkdir()
        shutil.copy2(ROOT / "scripts/render_banners.mjs", tmp / "scripts/render_banners.mjs")
        shutil.copy2(ROOT / "scripts/glass.mjs", tmp / "scripts/glass.mjs")
        os.symlink(ROOT / "assets/fonts", tmp / "assets/fonts")
        data = read_json(ROOT / "assets/banner_data.json")
        data["hero_release_speeds"]["status"] = "[PENDING FINAL QUALIFICATION RECEIPTS]"
        data["hero_release_speeds"]["tiles"][0]["title"] = "[PENDING] tok/s"
        (tmp / "assets/banner_data.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        result = subprocess.run(
            ["node", str(tmp / "scripts/render_banners.mjs"), "--hero-mode", "release-speeds"],
            capture_output=True, text=True, timeout=30,
        )
        require(result.returncode != 0,
                "release-speeds mode must fail closed when [PENDING] is present")
        require("[PENDING]" in (result.stdout + result.stderr),
                "release-speeds guard error must mention [PENDING] placeholders")


def verify_profile(path):
    profile = read_json(path)
    fields(profile, "profile", "device", "arch", "sm", "tp", "model", "context", "kv_cache_dtype",
           "kv_cache_limit", "shared_kv", "prefix_cache", "prefix_cache_flag",
           "embedding_table_storage", "vision", "tool_parser", "wire_id", "drafter", "adaptive",
           "policy", "export_args", "run_args")
    require(profile["context"] == 1048576 and profile["kv_cache_dtype"] == "fp8", "KV settings")
    require(profile["shared_kv"] is True, "shared KV defaults")
    require(profile["prefix_cache"] == "disk" and profile["prefix_cache_flag"] == "--prefix-cache-disk",
            "prefix cache defaults")
    require(profile["tp"] == 1 and profile["embedding_table_storage"] == "disk", "TP1 disk storage")
    require(profile["vision"] == "SigLIP2" and profile["tool_parser"] == "HY_V4_ARGUMENT_TAGS"
            and profile["wire_id"] == 11, "vision or tools")
    require(profile["adaptive"] is True and profile["drafter"] == "dfly6"
            and profile["policy"] == "confidence_head_with_lc", "adaptive DFly2.1")
    if profile["profile"] == "spark":
        require(profile["kv_cache_limit"] == "auto", "Spark must use kv_cache_limit auto")
        require(profile.get("memory_limit") == "-10G"
                and profile.get("embedding_table_cache_size") == "512M"
                and profile.get("recommended_reserve_gib") == "10-16",
                "Spark unified memory reserve and embedding cache metadata")
        require("--context" not in profile["run_args"]
                and "--mtp-adaptive-verification" not in profile["run_args"]
                and "-12G" not in profile["run_args"],
                "Spark run_args must omit --context, --mtp-adaptive-verification, and -12G")
    else:
        require(profile["kv_cache_limit"] == "memory", "PRO 6000 must use kv_cache_limit memory")

    plan = subprocess.check_output(["./install.sh", "--dry-run", "--gpu", profile["profile"]],
                                   text=True)
    require(profile["model"] in plan, "model mismatch")
    require(PUBLIC_ENGINE_REPO in plan and PUBLIC_ENGINE_BASE in plan,
            "public engine repo/base missing from dry-run")
    require(PUBLIC_RECIPES_REPO in plan and PUBLIC_RECIPES_BASE in plan,
            "public recipes repo/base missing from dry-run")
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
            require("--context" not in args and "--mtp-adaptive-verification" not in args,
                    "flare run must never pass --context or --mtp-adaptive-verification")
            if profile["profile"] == "pro6000":
                require("--memory-limit" not in args, "pro6000 must not force --memory-limit")
            else:
                require("-12G" not in args, "spark must never default to -12G")


def verify_toml():
    with open("recipes/flare-config.example.toml", "rb") as f:
        config = tomllib.load(f)
    require(config["defaults"]["embedding_table_storage"] == "disk", "Engram storage")
    require(config["memory"]["kv_cache_limit"] == "auto", "shared KV budget")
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
    rows = [line for line in Path(path).read_text(encoding="utf-8").splitlines()
            if re.match(r"^\| (Decode|Latency|Tau|Concurrency|Prefill)\b", line)]
    require(len(rows) == 5, "incomplete qualification table")
    expected = [
        ("103.07 -> 128.02 tok/s (1.242x, DFly2.1 d3)",
         "11.43 -> 15.39 tok/s (1.346x, DFly2.1 d3)"),
        ("9.702 -> 14.277 ms/round",
         "87.471 -> 134.877 ms/round"),
        ("1.8278 (40/40 exact)",
         "2.0753 (20/20 prompts, 4,513/4,513 IDs exact)"),
        ("182.12 -> 185.20 tok/s (c=16 wall e2e, 67/67 exact)",
         "24.97 M1 / 23.91 d3 tok/s (B4 wall e2e; B2 14.47 / 14.13)"),
        ("377.24 M1 vs 376.33 d3 tok/s (uncached / TTFT)",
         "53.1 M1 -> 53.8 d3 tok/s"),
    ]
    for row, (exp_rtx, exp_spark) in zip(rows, expected):
        cells = [cell.strip() for cell in row.strip("|").split("|")[1:]]
        require(cells == [exp_rtx, exp_spark],
                f"live receipt mismatch in {path}: got {cells!r}, expected {[exp_rtx, exp_spark]!r}")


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
    check("bundled patches and pins", verify_bundled_patches)
    check("zero private repo URLs", verify_no_private_repo_urls)
    check("staging pins and receipts", verify_pins)
    check("negative claim guards", verify_negative_claim_guards)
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
        check(f"qualified performance {file}", lambda: speed_table(file))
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
