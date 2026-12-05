# TrueForget on Kaggle

Use a notebook with one NVIDIA T4 and Internet enabled. In Add-ons then Secrets, add `HF_TOKEN` and enable access for this notebook. Accept the Llama model terms on Hugging Face with the same account. For checkpoint uploads, the token also needs write access to your private checkpoint repository.

After pushing the `abhiraj` branch, paste these Python cells in order. To resume, use the same commit and settings. The first cell keeps an existing checkout on the same branch.

## 1. Clone and enter the repository

```python
from pathlib import Path
import os
import subprocess
import sys

repo = Path('/kaggle/working/TrueForget')
branch = 'abhiraj'
if not repo.exists():
    subprocess.run([
        'git', 'clone', '--branch', branch, '--single-branch',
        'https://github.com/AbhirajSinghRajput005/TrueForget.git', str(repo),
    ], check=True)
os.chdir(repo)
sys.path.insert(0, str(repo))
assert subprocess.check_output(['git', 'branch', '--show-current'], text=True).strip() == branch
commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
print(commit)
os.environ['TRUEFORGET_WORK_DIR'] = '/kaggle/working'
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
```

## 2. Install dependencies

```python
%pip install -r /kaggle/working/TrueForget/requirements.txt
```

## 3. Log in

```python
from train.utils import login_hf

_ = login_hf()
print('Hugging Face login OK')
```

## 4. Run the smoke stage

```python
import os
import subprocess
import sys

# Uncomment to select Qwen if the Llama access check reports gated_access_denied.
# os.environ['MODEL_ID'] = 'Qwen/Qwen2.5-1.5B-Instruct'
subprocess.run([sys.executable, '-m', 'train.smoke_test', '--run-label', commit], check=True)
```

Paste the final `TRUEFORGET {...}` line back into chat. The log is under `/kaggle/working/logs/`. Completed checks are reused on rerun. Append a suffix to `commit` in the `--run-label` argument to rerun the checks after changing credentials or the GPU environment. The smoke model runs twice on CUDA, first with FP16 weights and then with NF4 weights and FP16 compute.

## Checkpoints and fresh sessions

Stage steps persist completion and summaries in `/kaggle/working/stages/`. When adding a training stage, include the code revision, model revision, data fingerprint and training settings in its `Stage` identity. Have each step write its outputs before returning. Save a complete Trainer checkpoint, including optimizer, scheduler and RNG state, at your chosen interval.

To persist a checkpoint across Kaggle sessions, pass `save_checkpoint(repo_id, slot, directory, token)` an explicit private Hugging Face model repo ID, a new slot such as `ft-step-200`, the complete checkpoint `Path`, and the token returned by `login_hf()`. Keep the returned commit SHA. In a fresh session, call `load_checkpoint(repo_id, slot, token, revision=sha)` and pass its returned path to the trainer's resume argument. Restore any stage state and artifacts you saved separately as needed. Each slot is immutable.
