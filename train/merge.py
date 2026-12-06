"""Merge a LoRA adapter and save an FP16 Transformers checkpoint."""

import argparse
import hashlib
from pathlib import Path

from train.config import WORK_DIR
from train.utils import Stage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--name", choices=("ft", "oracle"), required=True)
    args = parser.parse_args()
    out = WORK_DIR / "models" / args.name
    identity = {
        name: hashlib.sha256((args.adapter / name).read_bytes()).hexdigest()
        for name in ("adapter_config.json", "adapter_model.safetensors")
    }

    def merge(logger):
        import torch
        from peft import PeftConfig, PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        config = PeftConfig.from_pretrained(args.adapter)
        tok = AutoTokenizer.from_pretrained(args.adapter)
        base = AutoModelForCausalLM.from_pretrained(
            config.base_model_name_or_path, revision=config.revision, torch_dtype=torch.float16,
        )
        model = PeftModel.from_pretrained(base, args.adapter).merge_and_unload(safe_merge=True)
        model.config.use_cache = True
        model.save_pretrained(out)
        tok.save_pretrained(out)
        return {"model": str(out), "precision": "fp16"}

    Stage(f"merge-{args.name}", identity).run({"merge": merge})


if __name__ == "__main__":
    main()

