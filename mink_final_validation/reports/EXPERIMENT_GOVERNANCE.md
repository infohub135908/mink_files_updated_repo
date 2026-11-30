# Experiment governance

`experiments/experiment_manifest.csv` separates planned, completed, and blocked work. `environment_manifest.json` records the actual local environment. GPU work is `BLOCKED`, not completed.

For every future run, preserve command, commit, model config/count, tokenizer/dataset identity, seed, optimizer, token/step budget, context/batch/precision/backend/device, output path, and status. Keep raw stdout/metrics separate from summaries; never overwrite a failed result with an estimate.
