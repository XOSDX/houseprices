# Repository audit

Sources: supplied five-page academic report and `COMP90086_Final_Code.ipynb` (53 cells). Historical outputs agree on final CV MSE 53079.9, RMSE 230.4, MAE 159.4 and R² 0.661. Public Kaggle MSE 49419 comes from the report, not a new leaderboard lookup.

## Changes made
- Replaced corrupted notebook introduction and removed student IDs from it.
- Fixed undefined `Non` in Colab detection and handled absent `google` package for local Jupyter.
- Removed a Drive directory listing from a diagnostic error message; cleared all saved execution outputs, counts, cell metadata and widget state. Original training logic retained.
- Extracted six aggregate plots from saved notebook outputs. Did not redistribute individual property photos or the original PDF containing student IDs.
- Added accurate benchmark tables, code-based configuration, dependency guide, citation, and ignore rules. No license was generated without author permission.
- Static check: all code cells pass Python AST parsing. No full GPU run or synthetic smoke run was performed. No remote repository was modified.

## Scientific and implementation caveats
- In `stack_all`, level-2 CV reuses one precomputed OOF matrix, and stacker candidates are selected on the same fold scores. This is not fully independent end-to-end nested CV. For a stricter estimate, regenerate level-1 OOF features within each outer training fold, select candidates inside it, then score the held-out outer fold. The same applies to comparable-price, duplicate, calibration, and model-selection features. Do not change historical metrics until this has been rerun.
- `stack_all` also clips predictions using global training-label extrema and `best_meta_backbone` chooses a backbone from pooled OOF performance. For strict outer-fold evaluation, use only outer-training labels for these decisions.
- Near-duplicate listings can cross random stratified folds; grouped or deduplicated evaluation would better quantify transfer to unseen properties.
- The report describes MKL weights on a discrete grid {0,0.5,1,2} but Table I reports 1.5, 0.8 and 0.2. Inspect the actual implementation and generated weight artifacts before claiming a specific search grid in public documentation.
- The supplied saved fine-tuning logs contain a PyTorch multiprocessing cleanup AssertionError; training continued and final results were produced. If reproduced, try WORKERS=0 and inspect performance. The public copy clears these historical logs.
- `auto` adds extra models on GPUs with >=30 GB and reduces fine-tuned members on smaller GPUs. Explicit model lists are needed for comparability. Cache names and force flags require care when changing data/configuration; use a fresh work directory for a clean experiment.
- The dependency list is not a historical version lock. Save `pip freeze` and GPU/runtime details after a verified rerun. Review the actual external competition link and course release policy before publishing.
