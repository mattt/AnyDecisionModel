# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = [
#     "mlx==0.32.4",
# ]
# ///
"""Converts SenseNova Decision 4B to an MLX checkpoint for `MLXDecisionModel`.

    uvx --from huggingface_hub hf download sensenova/SenseNova-Decision-4B \
        --revision e45a98aeb216903eb96e8f0b446b93a2e1d4a454 --local-dir SenseNova-Decision-4B
    uv run scripts/convert-sensenova-decision.py SenseNova-Decision-4B SenseNova-Decision-4B-MLX-8bit
    uv run scripts/convert-sensenova-decision.py SenseNova-Decision-4B SenseNova-Decision-4B-MLX-4bit --bits 4
    uv run scripts/convert-sensenova-decision.py SenseNova-Decision-4B SenseNova-Decision-4B-MLX-bf16 --bf16

The checkpoint has the text layers and the classifier only,
so it answers questions about text and not about images or video.
The script reads the original files as data and runs none of the publisher's code:

- It keeps the tensors under `model.model.language_model.` and `model.lm_head.`,
  and leaves out the vision encoder and the box, time, and confidence heads.
- It quantizes each linear layer and the token embedding to 8 bits, in groups of 64,
  as `mlx_lm.convert -q --q-bits 8 --q-group-size 64` does.
  `--bits 4` quantizes them to 4 bits, and `--bf16` keeps them in bfloat16.
- It writes the classifier in float32.
- It adds 1 to the RMS norm weights that the original stores as offsets from 1,
  and writes them in float32, because bfloat16 can't hold every sum.
- It moves the channel axis of the `conv1d` weights to the end, as MLX expects.
  mlx-swift-lm changes the norms and the `conv1d` weights of a checkpoint
  only if the `conv1d` weights have the original layout, so it doesn't change them again.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from collections.abc import Iterator
from pathlib import Path

import mlx.core as mx

REPOSITORY = "sensenova/SenseNova-Decision-4B"
REVISION = "e45a98aeb216903eb96e8f0b446b93a2e1d4a454"
WEIGHTS_SHA256 = "b51c62081f01ef4877d39c31ca60aa1b8573e80d4609220255e264263dd42b73"

DEFAULT_BITS = 8
GROUP_SIZE = 64
CLASSES = 255

TEXT_PREFIX = "model.model.language_model."
CLASSIFIER = "model.lm_head.weight"

# The norms whose weights are offsets from 1.
# The norm in each `linear_attn` layer isn't one of them.
OFFSET_NORMS = (
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "self_attn.q_norm.weight",
    "self_attn.k_norm.weight",
)

LICENSE_FILES = ["LICENSE", "NOTICE", "licenses/Qwen-Apache-2.0.txt", "licenses/FLA-MIT.txt"]
TOKENIZER_FILES = ["native/tokenizer.json", "native/tokenizer_config.json"]

# The token at which the publisher's code reads the answer, and its ID at this revision.
READOUT_TOKEN = "<|fim_suffix|>"
READOUT_TOKEN_ID = 248_062


def convert(weights: dict[str, mx.array], *, bits: int | None) -> Iterator[tuple[str, mx.array]]:
    """Yields the name and value of each tensor of the MLX checkpoint.

    Without `bits`, the text layers stay in bfloat16.
    This empties `weights`, because the dictionary would keep every tensor in memory after its conversion.
    """
    for name in list(weights):
        value = weights.pop(name)
        if name == CLASSIFIER:
            if value.shape[0] != CLASSES:
                sys.exit(f"{name} has {value.shape[0]} rows, not {CLASSES}")
            yield "lm_head.weight", value.astype(mx.float32)
        elif name.startswith(TEXT_PREFIX):
            key = name.removeprefix(TEXT_PREFIX)
            path = f"model.{key}"
            if key == "norm.weight" or key.endswith(OFFSET_NORMS):
                yield path, value.astype(mx.float32) + 1
            elif key.endswith("conv1d.weight"):
                yield path, mx.contiguous(value.moveaxis(1, 2))
            elif bits and value.ndim == 2:  # a linear layer or the token embedding
                quantized, scales, biases = mx.quantize(value, group_size=GROUP_SIZE, bits=bits)
                module = path.removesuffix(".weight")
                yield f"{module}.weight", quantized
                yield f"{module}.scales", scales
                yield f"{module}.biases", biases
            else:
                yield path, value


def merge_added_tokens(tokenizer: dict, tokenizer_config: dict) -> None:
    """Adds the tokens that only `tokenizer_config.json` lists to the contents of `tokenizer.json`.

    Transformers reads both files, and swift-transformers reads added tokens from `tokenizer.json` only.
    """
    tokens = {token["id"]: token for token in tokenizer["added_tokens"]}
    for key, token in tokenizer_config["added_tokens_decoder"].items():
        tokens.setdefault(int(key), {"id": int(key), **token})
    tokenizer["added_tokens"] = [tokens[key] for key in sorted(tokens)]

    listed = {int(key): token["content"] for key, token in tokenizer_config["added_tokens_decoder"].items()}
    if listed != {key: token["content"] for key, token in tokens.items()}:
        sys.exit("tokenizer.json and tokenizer_config.json have different added tokens")
    if listed.get(READOUT_TOKEN_ID) != READOUT_TOKEN:
        sys.exit(f"The ID of {READOUT_TOKEN} is not {READOUT_TOKEN_ID}")


def configuration(source: dict, *, bits: int | None) -> dict:
    """Returns the `config.json` of the MLX checkpoint."""
    code_ids = source["head"]["source_choice_ids"]
    if len(code_ids) != CLASSES or len(set(code_ids)) != CLASSES:
        sys.exit(f"sensenova_decision/config.json: source_choice_ids must have {CLASSES} different token IDs")
    result = {
        "architectures": ["SenseNovaDecisionModel"],
        "model_type": "sensenova_decision",
        "dtype": "bfloat16",
        "num_classes": CLASSES,
        # The token ID of the option code that each row of the classifier belongs to.
        "option_code_token_ids": code_ids,
        "readout_token_id": READOUT_TOKEN_ID,
        "text_config": source["backbone"]["text_config"],
    }
    if bits:
        result["quantization"] = {"group_size": GROUP_SIZE, "bits": bits}
    return result


def model_card(*, bits: int | None) -> str:
    layers = (
        f"The text layers are quantized to {bits} bits, in groups of {GROUP_SIZE}."
        if bits
        else "The text layers are in bfloat16."
    )
    return f"""---
license: apache-2.0
base_model: {REPOSITORY}
library_name: mlx
---

# SenseNova Decision 4B for MLX, text only

This is a conversion of
[{REPOSITORY}](https://huggingface.co/{REPOSITORY}/tree/{REVISION})
at revision `{REVISION}`
for [AnyDecisionModel](https://github.com/mattt/AnyDecisionModel).
It answers choice, true-or-false, and score questions about text.

## Changes

These files were changed from the original:

- `model.safetensors` has the text layers and the 255-row classifier only.
  The vision encoder and the heads for boxes, event times, and their confidence are left out.
- {layers}
  The classifier is in float32.
- The RMS norm weights that the original stores as offsets from 1 include the 1, in float32.
- The `conv1d` weights have their channel axis last.
- The tensors have the names that mlx-swift-lm uses.
- `config.json` has the text configuration, the number of classes,
  the token ID of the option code for each row of the classifier,
  and the ID of the token at which the answer is read.
  It leaves out the settings of the vision encoder and the other heads.
- `tokenizer.json` also has the seven added tokens, such as `<tts_pad>`,
  that the original lists only in `tokenizer_config.json`.

`tokenizer_config.json`, `LICENSE`, `NOTICE`, and `licenses/` are unchanged.
The publisher's Python code isn't included.

## License

The original model and this conversion are licensed under the Apache License, Version 2.0.
See `LICENSE`, `NOTICE`, and `licenses/`.
"""


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert SenseNova Decision 4B to MLX, for text questions.")
    parser.add_argument("source", type=Path, help="a directory with the files of the original repository")
    parser.add_argument("output", type=Path, help="the directory to create")
    precision = parser.add_mutually_exclusive_group()
    # The default isn't set here, because argparse then accepts `--bits 8` together with `--bf16`.
    precision.add_argument(
        "--bits",
        type=int,
        choices=(4, 8),
        help=f"the bits for each weight of the text layers (default: {DEFAULT_BITS})",
    )
    precision.add_argument("--bf16", action="store_true", help="keep the text layers in bfloat16")
    arguments = parser.parse_args()
    source: Path = arguments.source
    output: Path = arguments.output
    bits: int | None = None if arguments.bf16 else arguments.bits or DEFAULT_BITS

    if output.exists():
        sys.exit(f"{output} exists")
    files = [*LICENSE_FILES, *TOKENIZER_FILES, "sensenova_decision/config.json", "model.safetensors"]
    if missing := [name for name in files if not (source / name).is_file()]:
        sys.exit(f"{source} has no {', '.join(missing)}")
    if sha256(source / "model.safetensors") != WEIGHTS_SHA256:
        sys.exit(f"model.safetensors is not the file of revision {REVISION}")
    source_config = json.loads((source / "sensenova_decision/config.json").read_text(encoding="utf-8"))
    config = configuration(source_config, bits=bits)
    tokenizer, tokenizer_config = (json.loads((source / name).read_text(encoding="utf-8")) for name in TOKENIZER_FILES)
    merge_added_tokens(tokenizer, tokenizer_config)

    weights = mx.load(str(source / "model.safetensors"))
    assert isinstance(weights, dict)
    converted = {}
    for name, value in convert(weights, bits=bits):
        if bits:
            # Quantizing one tensor at a time keeps the rest of the original weights out of memory.
            mx.eval(value)
        converted[name] = value

    output.mkdir(parents=True)
    mx.save_safetensors(str(output / "model.safetensors"), converted, metadata={"format": "mlx"})
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    (output / "README.md").write_text(model_card(bits=bits), encoding="utf-8")
    (output / "licenses").mkdir()
    for name in LICENSE_FILES:
        shutil.copyfile(source / name, output / name)
    # The original has the same indentation, so the added tokens are the only change.
    (output / "tokenizer.json").write_text(json.dumps(tokenizer, ensure_ascii=False, indent=2), encoding="utf-8")
    shutil.copyfile(source / "native/tokenizer_config.json", output / "tokenizer_config.json")

    size = (output / "model.safetensors").stat().st_size
    print(f"Wrote {len(converted)} tensors, {size:,} bytes, to {output}")


if __name__ == "__main__":
    main()
