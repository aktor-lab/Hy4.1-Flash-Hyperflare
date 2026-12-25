"""Check a consolidated Candidate B snapshot before starting an expensive export."""

import json
from pathlib import Path
import struct
import sys


def require(condition, reason):
    if not condition:
        raise SystemExit(f"Checkpoint check failed: {reason}")


def check(root, drafter):
    require((root / "config.json").is_file(), f"expected {drafter} checkpoint in {root}")
    cfg = json.loads((root / "config.json").read_text())
    quant = cfg.get("quantization_config", {})
    require(cfg.get("model_type") == "hy_v4_flash" and cfg.get("vision_config"), "expected Hy4.1 with vision")
    require(quant.get("quant_method") == "exl3" and quant.get("codebook") == "mul1"
            and quant.get("avg_bits", quant.get("bits")) == 4.1821, "expected Candidate B EXL3 MUL1")
    require(not (root / "hy41_overlays.json").exists(), "unexpected overlays on a consolidated model")
    weights = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    for file in set(weights.values()):
        require((root / file).is_file(), f"missing {file}")
    require(any(k.startswith("vit.layers.") for k in weights), "missing SigLIP2 weights")
    shards = {weights.get(f"model.layers.{i}.engram_layer.multi_head_embedding.embedding.weight")
              for i in (1, 11, 21, 31)}
    require(None not in shards and len(shards) == 4 and quant.get("ngram_bits") == 16,
            "expected four BF16 Engram shards")
    if drafter == "off":
        return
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
        shard = root / weights[key]
        if shard not in headers:
            with shard.open("rb") as stream:
                size, = struct.unpack("<Q", stream.read(8))
                require(size <= 100_000_000, "invalid safetensors header size")
                headers[shard] = json.loads(stream.read(size))
        dtype = headers[shard][key]["dtype"]
        if drafter == "fp8":
            require(dtype.startswith("F8_") and module + ".weight_scale_inv" in weights,
                    f"expected BlockFP8 in {module}")
        else:
            require(dtype == "BF16", f"expected BF16 in {module}")


if __name__ == "__main__":
    try:
        check(Path(sys.argv[1]), sys.argv[2])
    except (OSError, KeyError, ValueError, struct.error) as error:
        sys.exit(f"Checkpoint check failed: {error}")
