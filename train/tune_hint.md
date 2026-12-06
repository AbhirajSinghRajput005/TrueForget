# Phase 1 tuning order

Keep the same base revision, training recipe, hyperparameters, and seed for FT and the retain-only oracle. Each changed recipe creates its own run directory.

## FT misses the recall gate

1. Inspect exact-match misses for ambiguous prefixes, truncated continuations, or evaluator errors. Keep the gate unchanged and reevaluate the existing checkpoint if the evaluator needs a fix.
2. If the model is missing facts, increase epochs from 6 to 8, then consider 10.
3. If more epochs do not help, increase LoRA rank from 32 to 64 and keep alpha at twice the rank.
4. If training recall improves but held-out recall stays weak, ask Person B for more training paraphrases. Keep the held-out templates separate and regenerate both training inputs from the same template source.
5. Adjust learning rate last. Try a modest decrease from 2e-4 if training oscillates. Try a modest increase only if learning is slow and stable.

## Oracle exceeds the forget-set limit

1. Verify the 40/10 split, unique IDs, and that oracle rows match only the retain patients. Check the largest retain class per attribute against the uniform chance baseline.
2. Inspect the forget-set examples for prompt clues, ambiguous answers, and scoring errors. Fix leakage or evaluation errors at their source and reevaluate.
3. If both checks are clean, try fewer epochs or a lower rank as a matched FT/oracle experiment. Retain the FT recipe only if its gate still passes. Report the observed oracle accuracy and both chance baselines if the gap persists.

