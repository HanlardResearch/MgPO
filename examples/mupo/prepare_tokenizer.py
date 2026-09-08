#!/usr/bin/env python3
"""Create a Transformers-compatible tokenizer view without changing the model."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model_path")
    parser.add_argument("output_dir")
    args = parser.parse_args()

    source = Path(args.model_path)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    shutil.copy2(source / "tokenizer.json", output / "tokenizer.json")
    config = json.loads((source / "tokenizer_config.json").read_text())
    config["tokenizer_class"] = "PreTrainedTokenizerFast"
    extra_tokens = config.pop("extra_special_tokens", None)
    if extra_tokens:
        config["additional_special_tokens"] = extra_tokens
    (output / "tokenizer_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")

    chat_template = source / "chat_template.jinja"
    if chat_template.exists():
        shutil.copy2(chat_template, output / chat_template.name)
    print(f"prepared tokenizer in {output}")


if __name__ == "__main__":
    main()
