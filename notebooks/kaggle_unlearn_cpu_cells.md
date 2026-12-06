# Phase 3 CPU verification

Push train/unlearn.py and this file to abhiraj. Keep the Kaggle accelerator set to None. Turn on Internet for the public tiny model and package install.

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
os.environ['CUDA_VISIBLE_DEVICES'] = ''
```

## Cell 2 — Install the project dependencies

```python
%pip install -r /kaggle/working/TrueForget/requirements.txt
%pip uninstall -y torchao
```

## Cell 3 — Run both methods for two steps

```python
from tempfile import mkdtemp

tiny_model = 'hf-internal-testing/tiny-random-gpt2'
out = mkdtemp(prefix='trueforget-phase3-cpu-', dir='/kaggle/working')
for method, name in [('ga', 'unl_light'), ('npo', 'unl_heavy')]:
    subprocess.run([
        sys.executable, '-m', 'train.unlearn', '--cpu', '--tiny',
        '--ft', tiny_model, '--oracle', tiny_model, '--out', out,
        '--method', method, '--name', name, '--steps', '2', '--log-every', '1',
    ], check=True)
print('PHASE3_CPU_OUTPUT', out)
```

The tiny run uses four checked-in text rows per split and evaluates one patient per split with one template per attribute and phrasing. The output names exercise the save paths. They do not represent selected Phase 4 models. Budget roughly 1–5 minutes plus installation and model download. Paste both UNLEARN_CONFIG lines, all four UNLEARN_STEP lines, both UNLEARN_DONE lines, and PHASE3_CPU_OUTPUT.

## Full model command for Phase 4

After the CPU verification, use the Phase 2 export as an input for a future T4 run. Point --ft and --oracle to the two merged model folders. Give each experimental pair a fresh --out directory.

```bash
python -m train.unlearn --ft /path/to/models/ft --oracle /path/to/models/oracle \
  --out /kaggle/working/phase4-candidate --method ga --name unl_light \
  --steps 2 --log-every 1 --loss-tokens auto
```

Use --method npo with --beta 0.1 for NPO. Both methods use the same retain loss weight, set by --retain-weight. These example settings are for smoke verification before choosing a sweep.

## Utility contract

results/utility.json is a flat object with ft, oracle, unl_light, and unl_heavy keys. Each value is a held-out retain recall fraction from 0 to 1, using the same contains-match metric as the Phase 2 held-out gate. A candidate remains null until it is evaluated. Running both names in the same output directory fills all four keys. The tiny run writes its own utility file with the same schema.
