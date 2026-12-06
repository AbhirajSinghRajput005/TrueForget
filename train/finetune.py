"""Train one LoRA adapter and resume from the latest complete epoch."""

import argparse
import hashlib
import shutil
from pathlib import Path

from train.config import DATA_DIR, MODEL_ID, MODEL_REVISION, SEED
from train.utils import Stage, read_jsonl, seed_everything


def train(args, stage, source, logger):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM, AutoTokenizer,
        Trainer, TrainerCallback, TrainingArguments,
    )

    if not args.cpu and torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one CUDA device or pass --cpu for a test.")
    seed_everything(args.seed)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    dataset = []
    for row in read_jsonl(source):
        ids = tok.encode(row["text"], truncation=True, max_length=127)
        ids.append(tok.eos_token_id)
        dataset.append({"input_ids": ids})

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, torch_dtype=torch.float32 if args.cpu else torch.float16,
    )
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=2 * args.rank, target_modules="all-linear", task_type="CAUSAL_LM",
        revision=MODEL_REVISION,
    ))
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()

    def collate(features):
        batch = tok.pad(features, return_tensors="pt", pad_to_multiple_of=8)
        batch["labels"] = batch["input_ids"].masked_fill(batch["attention_mask"] == 0, -100)
        return batch

    class EpochSave(TrainerCallback):
        def on_save(self, training_args, state, control, **kwargs):
            path = stage.directory / f"checkpoint-{state.global_step}" / "complete"
            path.touch()
            logger.info("Saved complete checkpoint %s", path.parent)

        def on_log(self, training_args, state, control, logs=None, **kwargs):
            if logs:
                logger.info("step=%s %s", state.global_step, logs)

    checkpoints = sorted(stage.directory.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    for path in checkpoints:
        if not (path / "complete").exists():
            shutil.rmtree(path)
    latest = next((p for p in reversed(checkpoints) if p.exists()), None)
    if latest:
        logger.info("Resuming from %s", latest)
    trainer = Trainer(
        model=model, processing_class=tok, train_dataset=dataset, data_collator=collate,
        callbacks=[EpochSave()],
        args=TrainingArguments(
            output_dir=str(stage.directory), num_train_epochs=args.epochs,
            per_device_train_batch_size=4, gradient_accumulation_steps=4,
            learning_rate=args.lr, seed=args.seed, data_seed=args.seed,
            fp16=not args.cpu, use_cpu=args.cpu, gradient_checkpointing=not args.cpu,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            save_strategy="epoch", logging_steps=25, report_to="none",
            optim="adamw_torch",
        ),
    )
    trainer.train(resume_from_checkpoint=str(latest) if latest else None)
    trainer.save_model(str(args.out))
    return {"adapter": str(args.out), "examples": len(dataset),
            "steps": trainer.state.global_step, "epochs": trainer.state.epoch}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patients", choices=("all", "retain"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    if args.epochs < 1 or args.rank < 1 or args.lr <= 0:
        parser.error("epochs, rank and learning rate must be positive")
    args.out = args.out.resolve()
    source = args.data_dir / ("train.jsonl" if args.patients == "all" else "train_retain.jsonl")
    identity = {**vars(args), "out": str(args.out), "data_dir": str(args.data_dir.resolve()),
                "model": MODEL_ID, "revision": MODEL_REVISION,
                "data": hashlib.sha256(source.read_bytes()).hexdigest(),
                "code": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    stage = Stage(f"finetune-{args.patients}", identity)
    stage.run({"train": lambda logger: train(args, stage, source, logger)})


if __name__ == "__main__":
    main()

