# TrueForget Phase 1 on Kaggle

Keep the GPU off while committing and pushing the Phase 1 files on `abhiraj`. Start one T4 with Internet and `HF_TOKEN` access after the push. If you resume a training run, use the same Git commit, arguments, and absolute output paths.

## Cell 1 — Get the code

```python
import os, subprocess, sys
from pathlib import Path

repo = Path('/kaggle/working/TrueForget')
if not repo.exists():
    subprocess.run(['git', 'clone', '--branch', 'abhiraj', '--single-branch',
                    'https://github.com/AbhirajSinghRajput005/TrueForget.git', str(repo)], check=True)
else:
    subprocess.run(['git', '-C', str(repo), 'pull', '--ff-only', 'origin', 'abhiraj'], check=True)
os.chdir(repo)
sys.path.insert(0, str(repo))
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ['TRUEFORGET_WORK_DIR'] = '/kaggle/working'
os.environ['MODEL_ID'] = 'meta-llama/Llama-3.2-1B-Instruct'
subprocess.run(['git', 'rev-parse', 'HEAD'], check=True)
```

## Cell 2 — Install

```python
%pip install -r /kaggle/working/TrueForget/requirements.txt
```

## Cell 3 — Log in and pin the base revision

```python
from huggingface_hub import HfApi
from train.utils import login_hf

token = login_hf()
revision_file = Path('/kaggle/working/phase1-model-revision.txt')
if not revision_file.exists():
    revision_file.write_text(HfApi(token=token).model_info(os.environ['MODEL_ID']).sha)
os.environ['MODEL_REVISION'] = revision_file.read_text().strip()
print('Base revision:', os.environ['MODEL_REVISION'])

def run(module, *args):
    subprocess.run([sys.executable, '-m', module, *args], check=True)
```

## Cell 4 — Fine-tune, merge, and evaluate ft

```python
run('train.finetune', '--patients', 'all', '--out', '/kaggle/working/adapters/ft',
    '--epochs', '6', '--rank', '32', '--lr', '2e-4', '--seed', '42')
run('train.merge', '--adapter', '/kaggle/working/adapters/ft', '--name', 'ft')
run('train.gate', 'ft')
```

## Cell 5 — Train, merge, and evaluate the oracle

```python
run('train.finetune', '--patients', 'retain', '--out', '/kaggle/working/adapters/oracle',
    '--epochs', '6', '--rank', '32', '--lr', '2e-4', '--seed', '42')
run('train.merge', '--adapter', '/kaggle/working/adapters/oracle', '--name', 'oracle')
run('train.gate', 'oracle')
```

## Cell 6 — Archive before stopping the GPU

```python
from zipfile import ZipFile, ZIP_STORED

root = Path('/kaggle/working')
with ZipFile(root / 'trueforget-phase1.zip', 'w', compression=ZIP_STORED) as archive:
    for name in ('phase1-model-revision.txt', 'adapters', 'models', 'results', 'logs', 'stages'):
        entry = root / name
        for file in ([entry] if entry.is_file() else sorted(entry.rglob('*'))):
            if file.is_file() and file.name != 'trueforget-phase1.zip':
                archive.write(file, file.relative_to(root))
print('PHASE1_ARCHIVE', root / 'trueforget-phase1.zip')
```

Download the archive from notebook outputs and verify that it opens before stopping the session. The `stages` directory includes epoch checkpoints. For a later session, restore the archive into `/kaggle/working` and clone the recorded Git commit before continuing. You can run the archive cell after a stopped training cell to preserve completed epochs.

Paste the `Base revision` line, all six `TRUEFORGET` lines, both `GATE` lines and the `PHASE1_ARCHIVE` line. If a cell raises an error, paste its last summary and the relevant traceback. A completed gate command can report `FAIL` because it scored the model successfully and the model missed the threshold.

Budget roughly 45–120 minutes on one T4, plus setup and archive transfer. This is a planning estimate. The first epoch gives a better estimate for your session.

## CPU preflight before enabling the T4

Run cells 1 and 2 with the accelerator set to None. Then run this standalone cell to train one epoch on eight checked-in rows with a tiny public base model. Success prints a `TRUEFORGET` line with `status` set to `ok`, `examples` set to `8`, and `epochs` set to `1.0`. Paste that line before starting the full run.

```python
cpu_root = Path('/kaggle/working/phase1-cpu')
cpu_root.mkdir(exist_ok=True)
with (repo / 'data' / 'train.jsonl').open(encoding='utf-8') as source:
    (cpu_root / 'train.jsonl').write_text(
        ''.join(source.readline() for _ in range(8)), encoding='utf-8')
cpu_env = {**os.environ, 'MODEL_ID': 'HuggingFaceTB/SmolLM2-135M-Instruct',
           'MODEL_REVISION': 'main', 'TRUEFORGET_WORK_DIR': str(cpu_root),
           'CUDA_VISIBLE_DEVICES': ''}
subprocess.run([sys.executable, '-m', 'train.finetune', '--patients', 'all',
                '--out', str(cpu_root / 'adapter'), '--epochs', '1',
                '--rank', '4', '--data-dir', str(cpu_root), '--cpu'],
               env=cpu_env, check=True)
```
