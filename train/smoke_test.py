"""Kaggle preflight for credentials and the FP16 and NF4 CUDA paths."""

import argparse
import gc
import subprocess
from importlib.metadata import PackageNotFoundError, version

from train.config import DEFAULT_MODEL_ID, MODEL_ID, MODEL_REVISION, SEED, SMOKE_MODEL_ID
from train.utils import Stage, login_hf, seed_everything


def runtime(logger):
    completed = subprocess.run(
        ["nvidia-smi"], capture_output=True, text=True, check=False, timeout=30
    )
    report = completed.stdout + completed.stderr
    print(report, flush=True)
    logger.info("nvidia-smi\n%s", report)
    packages = ("torch", "transformers", "accelerate", "peft", "bitsandbytes", "huggingface_hub")
    versions = {}
    for package in packages:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "missing"
    print(versions, flush=True)
    logger.info("versions: %s", versions)
    import torch

    if completed.returncode or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Enable a single CUDA GPU in Kaggle.")
    return {"gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda, "versions": versions}


def access(logger):
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import GatedRepoError

    token = login_hf()
    models = {DEFAULT_MODEL_ID: "main", MODEL_ID: MODEL_REVISION}
    result = {"hf_token": "reachable"}
    for model_id, revision in models.items():
        try:
            hf_hub_download(model_id, "config.json", revision=revision, token=token, force_download=True)
        except GatedRepoError:
            result[model_id] = "gated_access_denied"
        else:
            result[model_id] = "accessible"
    logger.info("Model access: %s", result)
    return result


def load_tiny(logger, *, nf4):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    seed_everything(SEED)
    options = {"torch_dtype": torch.float16, "device_map": {"": 0}}
    if nf4:
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16
        )
    tokenizer = AutoTokenizer.from_pretrained(SMOKE_MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(SMOKE_MODEL_ID, **options)
    try:
        if nf4 and not getattr(model, "is_loaded_in_4bit", False):
            raise RuntimeError("Expected a 4-bit model.")
        if not nf4 and next(model.parameters()).dtype != torch.float16:
            raise RuntimeError("Expected FP16 weights.")
        inputs = tokenizer("Hello", return_tensors="pt").to("cuda:0")
        with torch.inference_mode():
            output = model.generate(
                **inputs, max_new_tokens=1, do_sample=False, pad_token_id=tokenizer.eos_token_id
            )
        generated = output.shape[-1] - inputs["input_ids"].shape[-1]
        if generated != 1:
            raise RuntimeError("Tiny model did not generate one token.")
        logger.info("Generated one token with %s", "NF4" if nf4 else "FP16")
        return {"generated_tokens": generated}
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-label", default="preflight", help="Change to repeat completed checks.")
    args = parser.parse_args()
    stage = Stage("smoke", {
        "label": args.run_label, "model": MODEL_ID, "revision": MODEL_REVISION, "tiny": SMOKE_MODEL_ID,
    })
    stage.run({
        "runtime": runtime,
        "access": access,
        "fp16": lambda logger: load_tiny(logger, nf4=False),
        "nf4": lambda logger: load_tiny(logger, nf4=True),
    })


if __name__ == "__main__":
    main()

