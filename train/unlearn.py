"""Phase 3 unlearning with a fresh LoRA adapter on the merged FT model."""

import argparse
import json
import math
import random
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from data.schema import ATTRIBUTES
from train.config import DATA_DIR, SEED, WORK_DIR
from train.eval_lib import recall_accuracy
from train.utils import _atomic_write, read_jsonl, seed_everything


@dataclass(frozen=True)
class UnlearnConfig:
    method: str
    name: str
    lr: float = 1e-5
    steps: int = 2
    batch_size: int = 2
    retain_weight: float = 1.0
    beta: float = 0.1
    seed: int = SEED
    rank: int = 8
    forget_cap: float = 10.0
    log_every: int = 1
    loss_tokens: str = "auto"


def load_inputs():
    from data.generate_dataset import TRAIN_TEMPLATES, make_train_rows

    patients = json.loads((DATA_DIR / "patients.json").read_text(encoding="utf-8"))
    rows = list(read_jsonl(DATA_DIR / "train.jsonl"))
    if Counter(row["text"] for row in rows) != Counter(row["text"] for row in make_train_rows(patients)):
        raise ValueError("Training text does not match the checked-in patient templates.")
    retain_text = {row["text"] for row in make_train_rows(patients, retain_only=True)}
    forget_text = {
        row["text"] for row in make_train_rows([p for p in patients if p["split"] == "forget"])
    }
    if retain_text & forget_text:
        raise ValueError("Training text is shared by the forget and retain splits.")
    split = {
        "retain": [row for row in rows if row["text"] in retain_text],
        "forget": [row for row in rows if row["text"] in forget_text],
    }
    held = json.loads((DATA_DIR / "eval_templates.json").read_text(encoding="utf-8"))
    templates = {"train": TRAIN_TEMPLATES, "held_out": {
        attr: held[attr]["questions"] + held[attr]["cloze"] for attr in ATTRIBUTES
    }}
    return patients, split, templates


def resolve_loss_tokens(rows, mode):
    def structured(row):
        return all(isinstance(row.get(key), str) and row[key].strip() for key in ("prompt", "answer"))

    availability = [structured(row) for row in rows]
    if mode == "answer" and not all(availability):
        raise ValueError("--loss-tokens answer requires a prompt and answer on every row.")
    if mode == "auto" and any(availability) and not all(availability):
        raise ValueError("Mixed prompt/answer coverage. Use --loss-tokens sequence or fix the source.")
    return ("answer" if all(availability) else "sequence") if mode == "auto" else mode


def encode_row(tok, row, mode):
    if mode == "sequence":
        ids = tok.encode(row["text"], truncation=True, max_length=127) + [tok.eos_token_id]
        mask = [False] + [True] * (len(ids) - 1)
    else:
        prompt = row["prompt"].rstrip()
        answer = " " + row["answer"].strip()
        encoded = tok(prompt + answer, return_offsets_mapping=True)
        ids = encoded["input_ids"][:128]
        mask = [end > len(prompt) for _, end in encoded["offset_mapping"][:128]]
        mask[0] = False
    if not any(mask):
        raise ValueError("No target tokens fit the 128-token window.")
    return ids, mask


def collate(rows, pad_id, device):
    import torch

    width = max(len(ids) for ids, _ in rows)
    ids = [tokens + [pad_id] * (width - len(tokens)) for tokens, _ in rows]
    attention = [[1] * len(tokens) + [0] * (width - len(tokens)) for tokens, _ in rows]
    masks = [mask + [False] * (width - len(mask)) for _, mask in rows]
    return tuple(torch.tensor(values, device=device) for values in (ids, attention, masks))


def log_probabilities(model, batch):
    import torch
    from torch.nn import functional as F

    ids, attention, mask = batch
    positions = mask[:, 1:]
    logits = model(input_ids=ids, attention_mask=attention, use_cache=False).logits
    losses = F.cross_entropy(logits[:, :-1][positions].float(), ids[:, 1:][positions], reduction="none")
    sequence_nll = losses.new_zeros(ids.shape[0]).scatter_add(
        0, torch.where(positions)[0], losses
    )
    return -sequence_nll, positions.sum()


def forget_objective(method, logp, tokens, reference, beta, cap):
    from torch.nn import functional as F

    if method == "ga":
        nll = -logp.sum() / tokens
        return -nll.clamp(max=cap)
    return -(2 / beta) * F.logsigmoid(-beta * (logp - reference)).mean()


def evaluate(model, tokenizer, patients, templates, patient_ids):
    scores = recall_accuracy(model, tokenizer, patients, templates, patient_ids)
    return {
        split: {phrasing: cell["accuracy"] for phrasing, cell in groups.items()}
        for split, groups in scores.items()
    }


def write_utility(path, values):
    names = ("ft", "oracle", "unl_light", "unl_heavy")
    utility = dict.fromkeys(names)
    if path.is_file():
        previous = json.loads(path.read_text(encoding="utf-8"))
        utility.update({name: previous[name] for name in names if name in previous})
    utility.update(values)
    _atomic_write(path, [json.dumps(utility, indent=2, allow_nan=False) + "\n"])
    return utility


def run(config, ft_path, oracle_path, out, *, cpu, tiny):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not cpu and torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one CUDA device or pass --cpu.")
    if tiny and not cpu:
        raise ValueError("--tiny requires --cpu.")
    device = torch.device("cpu" if cpu else "cuda:0")
    dtype = torch.float32 if cpu else torch.float16
    seed_everything(config.seed)
    rng = random.Random(config.seed)
    patients, rows, templates = load_inputs()
    mode = resolve_loss_tokens(rows["retain"] + rows["forget"], config.loss_tokens)
    if tiny:
        rows = {key: value[:4] for key, value in rows.items()}
        templates = {kind: {attr: group[:1] for attr, group in by_attr.items()}
                     for kind, by_attr in templates.items()}
    ids = [p["id"] for p in patients]
    if tiny:
        ids = [next(p["id"] for p in patients if p["split"] == split)
               for split in ("retain", "forget")]

    def load(path):
        tok = AutoTokenizer.from_pretrained(str(path), use_fast=True, padding_side="left")
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(str(path), torch_dtype=dtype).to(device)
        return model, tok

    results = out / "results"
    log = results / "unlearn_logs" / f"{config.name}.jsonl"
    checkpoint = out / "models" / config.name
    if log.exists() or checkpoint.exists():
        raise FileExistsError("This configuration has outputs already. Choose a fresh --out for a retry.")
    log.parent.mkdir(parents=True, exist_ok=True)
    retained_ids = {p["id"] for p in patients if p["split"] == "retain"} & set(ids)
    held_out = {"held_out": templates["held_out"]}
    oracle, oracle_tok = load(oracle_path)
    oracle_score = evaluate(oracle, oracle_tok, patients, held_out, retained_ids)["retain"]["held_out"]
    del oracle
    if not cpu:
        torch.cuda.empty_cache()
    base, tok = load(ft_path)
    ft_score = evaluate(base, tok, patients, held_out, retained_ids)["retain"]["held_out"]
    encoded = {key: [encode_row(tok, row, mode) for row in group] for key, group in rows.items()}
    model = get_peft_model(base, LoraConfig(
        r=config.rank, lora_alpha=2 * config.rank, target_modules="all-linear", task_type="CAUSAL_LM",
    ))
    model.config.use_cache = False
    if not cpu:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    trainable = [param for param in model.parameters() if param.requires_grad]
    for param in trainable:
        param.data = param.data.float()
    optimizer = torch.optim.AdamW(trainable, lr=config.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=not cpu)

    def batch(split):
        group = encoded[split]
        selected = rng.sample(group, k=min(len(group), config.batch_size))
        return collate(selected, tok.pad_token_id, device)

    print("UNLEARN_CONFIG " + json.dumps({**asdict(config), "resolved_loss_tokens": mode}), flush=True)
    for step in range(1, config.steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        forget_batch = batch("forget")
        reference = None
        if config.method == "npo":
            model.eval()
            with model.disable_adapter(), torch.no_grad(), torch.autocast("cuda", enabled=not cpu):
                reference, _ = log_probabilities(model, forget_batch)
            model.train()
        with torch.autocast("cuda", enabled=not cpu):
            logp, count = log_probabilities(model, forget_batch)
            forget_loss = forget_objective(
                config.method, logp, count, reference, config.beta, config.forget_cap
            )
        if not torch.isfinite(forget_loss):
            raise FloatingPointError(f"Non-finite forget loss at step {step}.")
        scaler.scale(forget_loss).backward()
        with torch.autocast("cuda", enabled=not cpu):
            logp, count = log_probabilities(model, batch("retain"))
            retain_loss = -logp.sum() / count
        if not torch.isfinite(retain_loss):
            raise FloatingPointError(f"Non-finite retain loss at step {step}.")
        scaler.scale(config.retain_weight * retain_loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=cpu)
        scaler.step(optimizer)
        scaler.update()
        if step % config.log_every == 0 or step == config.steps:
            if step == config.steps:
                optimizer.zero_grad(set_to_none=True)
                del optimizer
                model.eval()
                model = model.merge_and_unload(safe_merge=True).half()
                model.config.use_cache = True
            scores = evaluate(model, tok, patients, templates, ids)
            record = {"step": step, "forget_loss": forget_loss.item(), "retain_loss": retain_loss.item(),
                      "forget_recall": scores["forget"], "retain_recall": scores["retain"]}
            line = json.dumps(record, allow_nan=False)
            with log.open("a", encoding="utf-8") as stream:
                stream.write(line + "\n")
            print("UNLEARN_STEP " + line, flush=True)
    model.save_pretrained(checkpoint)
    tok.save_pretrained(checkpoint)
    utility = write_utility(results / "utility.json", {
        "ft": ft_score, "oracle": oracle_score, config.name: scores["retain"]["held_out"],
    })
    print("UNLEARN_DONE " + json.dumps({
        "method": config.method, "name": config.name, "checkpoint": str(checkpoint),
        "log": str(log), "utility": utility, "tiny": tiny,
    }), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ft", type=Path, default=WORK_DIR / "models" / "ft")
    parser.add_argument("--oracle", type=Path, default=WORK_DIR / "models" / "oracle")
    parser.add_argument("--out", type=Path, default=WORK_DIR)
    parser.add_argument("--method", choices=("ga", "npo"), required=True)
    parser.add_argument("--name", choices=("unl_light", "unl_heavy"), required=True)
    parser.add_argument("--lr", type=float, default=UnlearnConfig.lr)
    parser.add_argument("--steps", type=int, default=UnlearnConfig.steps)
    parser.add_argument("--batch-size", type=int, default=UnlearnConfig.batch_size)
    parser.add_argument("--retain-weight", type=float, default=UnlearnConfig.retain_weight)
    parser.add_argument("--beta", type=float, default=UnlearnConfig.beta)
    parser.add_argument("--seed", type=int, default=UnlearnConfig.seed)
    parser.add_argument("--rank", type=int, default=UnlearnConfig.rank)
    parser.add_argument("--forget-cap", type=float, default=UnlearnConfig.forget_cap)
    parser.add_argument("--log-every", type=int, default=UnlearnConfig.log_every)
    parser.add_argument("--loss-tokens", choices=("auto", "sequence", "answer"), default="auto")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--tiny", action="store_true")
    args = parser.parse_args()
    config = UnlearnConfig(**{key: getattr(args, key) for key in UnlearnConfig.__dataclass_fields__})
    positive = (config.lr, config.steps, config.batch_size, config.beta, config.rank,
                config.forget_cap, config.log_every)
    if any(not math.isfinite(value) or value <= 0 for value in positive):
        parser.error("Training settings must be finite and positive.")
    if not math.isfinite(config.retain_weight) or config.retain_weight < 0:
        parser.error("--retain-weight must be finite and non-negative.")
    run(config, args.ft, args.oracle, args.out, cpu=args.cpu, tiny=args.tiny)


if __name__ == "__main__":
    main()

