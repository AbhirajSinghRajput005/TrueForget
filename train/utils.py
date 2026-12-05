"""Stage state, reproducibility, and private checkpoint transport."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import re
from collections.abc import Callable, Iterable, Iterator, Mapping
from pathlib import Path
from tempfile import NamedTemporaryFile

from train.config import WORK_DIR


def seed_everything(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def login_hf() -> str:
    from huggingface_hub import login
    from kaggle_secrets import UserSecretsClient

    try:
        token = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        raise RuntimeError("Enable the HF_TOKEN secret for this Kaggle notebook.") from None
    if not token:
        raise RuntimeError("HF_TOKEN is empty.")
    login(token=token, add_to_git_credential=False)
    return token


def read_jsonl(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected a JSON object")
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
            yield row


def _atomic_write(path: Path, lines: Iterable[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            stream.writelines(lines)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            temporary.replace(path)
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    _atomic_write(path, (json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def _component(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value):
        raise ValueError(f"Invalid stage or checkpoint name: {value!r}")
    return value


class Stage:
    """Persist completed steps and print one pasteable summary per invocation.

    Use one writer per stage and identity. A step must commit its outputs before
    returning its summary fields. Interrupted steps run again and can restore
    their latest trainer checkpoint from disk or the Hub.
    """

    def __init__(self, name: str, identity: dict, work_dir: Path = WORK_DIR):
        self.name = _component(name)
        encoded = json.dumps(identity, sort_keys=True, allow_nan=False)
        self.run_id = hashlib.sha256(encoded.encode()).hexdigest()[:20]
        self.directory = work_dir / "stages" / name / self.run_id
        self.state_path = self.directory / "state.json"
        self.log_path = work_dir / "logs" / f"{name}-{self.run_id}.log"

    def run(self, steps: Mapping[str, Callable[[logging.Logger], dict]]) -> dict:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        state = {}
        summary = {"stage": self.name, "run": self.run_id, "log": str(self.log_path)}
        logger = logging.Logger(self.name)
        handler = logging.FileHandler(self.log_path, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(handler)
        try:
            if self.state_path.exists():
                state = json.loads(self.state_path.read_text(encoding="utf-8"))
            for name, step in steps.items():
                if name in state:
                    logger.info("Reusing completed step %s", name)
                    continue
                summary["step"] = name
                logger.info("Running %s", name)
                updated = {**state, name: step(logger)}
                _atomic_write(self.state_path, [json.dumps(updated, allow_nan=False)])
                state = updated
                logger.info("Completed %s: %s", name, state[name])
            summary.pop("step", None)
            summary.update(status="ok", checks=state)
        except BaseException as exc:
            logger.error("Stage stopped: %s", type(exc).__name__)
            summary.update(status="failed", error=type(exc).__name__, checks=state)
            raise
        finally:
            handler.close()
            print("TRUEFORGET " + json.dumps(summary), flush=True)
        return summary


def _private_api(repo_id: str, token: str, *, create: bool):
    from huggingface_hub import HfApi

    if not token:
        raise ValueError("A Hugging Face token is required for checkpoint access.")
    api = HfApi(token=token)
    if create:
        api.create_repo(repo_id, private=True, exist_ok=True)
    if api.repo_info(repo_id).private is not True:
        raise ValueError(f"Checkpoint repository must be private: {repo_id}")
    return api


def save_checkpoint(repo_id: str, slot: str, directory: Path, token: str) -> str:
    """Upload a complete checkpoint to a fresh slot and return its commit SHA."""
    prefix = f"checkpoints/{_component(slot)}"
    if not directory.is_dir() or not any(p.is_file() for p in directory.rglob("*")):
        raise ValueError(f"Empty or missing checkpoint directory: {directory}")
    api = _private_api(repo_id, token, create=True)
    head = api.repo_info(repo_id).sha
    if any(name.startswith(prefix + "/") for name in api.list_repo_files(repo_id, revision=head)):
        raise FileExistsError(f"Checkpoint slot already exists: {slot}")
    commit = api.upload_folder(
        repo_id=repo_id, folder_path=directory, path_in_repo=prefix,
        parent_commit=head, commit_message=f"Save checkpoint {slot}",
    )
    return commit.oid


def load_checkpoint(
    repo_id: str, slot: str, token: str, *, revision: str = "main"
) -> Path:
    """Return a local snapshot path for a named checkpoint."""
    from huggingface_hub import snapshot_download

    prefix = f"checkpoints/{_component(slot)}"
    api = _private_api(repo_id, token, create=False)
    commit = api.repo_info(repo_id, revision=revision).sha
    if not any(
        name.startswith(prefix + "/")
        for name in api.list_repo_files(repo_id, revision=commit)
    ):
        raise FileNotFoundError(f"Checkpoint slot does not exist: {slot}")
    snapshot = snapshot_download(
        repo_id, revision=commit, allow_patterns=f"{prefix}/*", token=token
    )
    return Path(snapshot) / prefix

