# Matched FT and oracle on Kaggle

Push the runner to the abhiraj branch before opening the notebook. Run these cells in order. A retry with the same code, data, base revision, and flags resumes the same run while its working files are available. This runner stores its own state under /kaggle/working/stages/ft-oracle and starts a fresh matched run on first use.

## Cell 1 — Get the code

```python
import os, subprocess, sys
from pathlib import Path

repo = Path("/kaggle/working/TrueForget")
if not repo.exists():
    subprocess.run(["git", "clone", "--branch", "abhiraj", "--single-branch",
                    "https://github.com/AbhirajSinghRajput005/TrueForget.git", str(repo)], check=True)
else:
    subprocess.run(["git", "-C", str(repo), "pull", "--ff-only", "origin", "abhiraj"], check=True)
os.chdir(repo)
sys.path.insert(0, str(repo))
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TRUEFORGET_WORK_DIR"] = "/kaggle/working"
os.environ["MODEL_ID"] = "meta-llama/Llama-3.2-1B-Instruct"
os.environ["MODEL_REVISION"] = "9213176726f574b556790deb65791e0c5aa438b6"
```

## Cell 2 — Install and audit

```python
%pip install -r /kaggle/working/TrueForget/requirements.txt
%pip uninstall -y torchao

subprocess.run([sys.executable, "-m", "train.run_ft_oracle", "--audit-only"], check=True)
```

## Cell 3 — Run on one T4 with internet enabled

Grant this notebook access to your HF_TOKEN Kaggle secret.

```python
from train.utils import login_hf

_ = login_hf()
subprocess.run([
    sys.executable, "-m", "train.run_ft_oracle",
    "--epochs", "6", "--rank", "32", "--lr", "2e-4", "--seed", "42",
    "--export-dir", "/kaggle/working/trueforget-phase1-export",
], check=True)
```

## Save and reuse the models

The command copies the two models into the export folder and writes manifest.json after the copies finish. A folder in the live session is temporary. Save a private notebook version with outputs included and verify that the saved version contains the export folder and manifest. Use that saved output as a Kaggle input when you need the models again.

Based on the previous T4 runs, training alone took about 25 minutes combined. Budget roughly 35–50 minutes total for loading, training, merging, evaluation, and copying, plus any cold downloads and time Kaggle spends saving outputs.

Paste DATA_AUDIT, both GATE lines, GATE_REPORT, and EXPORT_READY. If a stage crashes, paste its failed TRUEFORGET summary and traceback. Wait for gate confirmation before starting unlearning.

