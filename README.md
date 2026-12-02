# Audio Generation Project

The project trains a grapheme-to-phoneme model on CMUdict and uses Kokoro-82M to turn pronunciations into speech. GitHub Actions validates new pronunciation data, checks for drift, retrains the model, and uploads the model, metrics, monitoring reports, and audio.

## Project files

- `model.py` trains the character-level LSTM pronunciation model and generates the audio sample.
- `prepare_new_data.py` validates the incoming pronunciation CSV.
- `monitor.py` checks data distributions and model metrics, then records monitoring results and alerts.
- `dvc.yaml` defines data preparation, training, and monitoring stages.
- `.github/workflows/train.yml` runs the pipeline on data/code pushes, weekly, or manually.
- `data/new_data.csv` is the current labelled update batch. Replace or extend this file when adding pronunciation examples.

## Update data format

Use a UTF-8 CSV with the following two columns. Pronunciations use CMU ARPAbet tokens separated by spaces.

```csv
word,pronunciation
example,IH0 G Z AE1 M P AH0 L
```

Push a valid update to `data/new_data.csv`. The workflow rejects malformed rows before training. It assigns accepted update words to training and selects validation spellings from the remaining data using a fixed seed. Changing the data can change the validation set.

## Workflow runs

The Task 3 workflow defines three triggers.

- A push to `main` or `feat/task3-retraining-monitoring` that changes one of the tracked project paths, including `data/new_data.csv`.
- A weekly schedule at 09:17 ICT on Mondays. Scheduled runs use the workflow on the default branch.
- A manual run with either `retrain` or `monitor` selected.

A run checks word-length and phone-count distributions using the Population Stability Index. A score of `0.20` or higher, or a missing baseline, calls for retraining. Push, scheduled and manual `retrain` events run the full pipeline. Manual `monitor` refreshes the monitoring records when retraining is unnecessary.

[Actions run #11](https://github.com/NguyenJam/Jan2026-SDMD-HCM-3/actions/runs/45796304384) shows a successful push-triggered run on the Task 3 branch, including DVC restore and push. The [final model comparison](report-evidence/README.md) contains the evaluator, results and prediction records for the separate held-out test. The [CMUdict data engineering handover](https://github.com/NguyenJam/Jan2026-SDMD-HCM-3/pull/1) is on `main`.

## DVC storage setup

The workflow uses the repository’s `DAGSHUB_TOKEN` Actions secret to pull and push outputs to the configured DagsHub DVC remote.

DVC records pipeline stage hashes in `dvc.lock`. Later runs can use the lockfile to restore matching cached files before processing an update.

## Run locally

```bash
python -m pip install -r requirements.txt
python prepare_new_data.py
dvc repro
```

The default demo text is stored in `data/demo_text.txt`. The generated outputs are written to `artifacts/`, with monitoring reports and any alerts written under `monitoring/`.
