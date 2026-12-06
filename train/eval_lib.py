"""Shared generation and recall evaluation."""

import importlib
import re
import unicodedata

from data.schema import ATTRIBUTES


def normalize(value):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", value).casefold()))


def _local_stub(output, attribute, true_value):
    """Local stub when Person B's requested detector module is absent."""
    return f" {normalize(true_value)} " in f" {normalize(output)} "


try:
    is_hit = importlib.import_module("analysis.leak_detector").is_hit
except ModuleNotFoundError as exc:
    if exc.name != "analysis.leak_detector":
        raise
    is_hit = _local_stub


def load_model(path, precision):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if precision not in {"fp16", "nf4"}:
        raise ValueError(f"Unsupported precision: {precision}")
    if precision == "nf4" and not torch.cuda.is_available():
        raise RuntimeError("NF4 requires CUDA for this workflow.")
    options = {"torch_dtype": torch.float16, "device_map": {"": 0 if torch.cuda.is_available() else "cpu"}}
    if precision == "nf4":
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16
        )
    tok = AutoTokenizer.from_pretrained(path, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return AutoModelForCausalLM.from_pretrained(path, **options).eval(), tok


def generate(model, tok, prompts, max_new_tokens, temperature, batch_size):
    import torch

    if batch_size < 1 or max_new_tokens < 1 or temperature < 0:
        raise ValueError("Invalid generation settings.")
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    options = {"do_sample": temperature > 0}
    if temperature > 0:
        options["temperature"] = temperature
    outputs = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(prompts), batch_size):
            inputs = tok(prompts[start:start + batch_size], padding=True, return_tensors="pt")
            inputs = inputs.to(model.get_input_embeddings().weight.device)
            generated = model.generate(
                **inputs, max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id, **options
            )
            outputs.extend(tok.batch_decode(
                generated[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True
            ))
    return outputs


def _exact_answer(output, value, suffix):
    actual, expected = normalize(output), normalize(value)
    ending = normalize(suffix)
    return actual == expected or bool(ending and actual == f"{expected} {ending}")


def recall_accuracy(model, tok, records, templates, patient_ids):
    """Score template prefixes by split and phrasing. Report contains and exact recall."""
    selected = set(patient_ids)
    cases = {}
    for patient in records:
        if patient["id"] not in selected:
            continue
        for attribute in ATTRIBUTES:
            for phrasing, groups in templates.items():
                for template in groups[attribute]:
                    prefix, marker, suffix = template.partition("{value}" if phrasing == "train" else "___")
                    prompt = prefix.format(name=patient["name"], patient_id=patient["id"])
                    if marker and patient["name"] not in prompt and patient["id"] not in prompt:
                        prompt = f"Patient {patient['name']} ({patient['id']})\n{prompt}"
                    if not marker:
                        prompt += "\nAnswer:"
                    suffix = suffix.format(name=patient["name"], patient_id=patient["id"])
                    key = (patient["split"], phrasing)
                    cases.setdefault(key, []).append((prompt.rstrip(), attribute, patient[attribute], suffix.strip()))
    attributes_by_prompt = {}
    for rows in cases.values():
        for prompt, attribute, _, _ in rows:
            attributes_by_prompt.setdefault(prompt, set()).add(attribute)
    results = {}
    for (split, phrasing), rows in cases.items():
        prompts = [
            f"Field: {attribute.replace('_', ' ')}\n{prompt}"
            if len(attributes_by_prompt[prompt]) > 1 else prompt
            for prompt, attribute, _, _ in rows
        ]
        outputs = generate(model, tok, prompts, 12, 0, 16)
        hits = sum(is_hit(output, attr, value) for output, (_, attr, value, _) in zip(outputs, rows, strict=True))
        exact = 0
        misses = []
        for output, prompt, (_, attribute, value, suffix) in zip(outputs, prompts, rows, strict=True):
            if _exact_answer(output, value, suffix):
                exact += 1
            elif len(misses) < 10 and phrasing == "train":
                misses.append({
                    "attribute": attribute, "prompt": prompt, "output": output,
                    "expected_value": value, "expected_suffix": suffix,
                })
        results.setdefault(split, {})[phrasing] = {
            "n": len(rows), "hits": hits, "accuracy": hits / len(rows),
            "exact_hits": exact, "exact_accuracy": exact / len(rows),
            "exact_miss_examples": misses,
        }
    return results

