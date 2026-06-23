# Project Structure

This repository is organized so the runnable web app is easy to find and the supporting research code is clearly separated.

## Top-Level Layout

```text
Archive/
|-- app.py
|-- retinascope/
|-- research/
|-- docs/
|-- pyproject.toml
|-- uv.lock
|-- .python-version
`-- .gitignore
```

## Runtime Files

### `app.py`

The project launcher. Run this file from the repository root to start the Flask server.

```powershell
.venv\Scripts\python.exe app.py
```

### `retinascope/`

The application package. This folder contains everything the demo needs at runtime:

- `app.py`: Flask backend, routes, model loading, inference, SEPIA scoring, and image/report APIs.
- `gpt5_report.py`: optional GPT report generation helper.
- `templates/`: landing page and dashboard HTML.
- `models/`: trained classifier and segmentation checkpoints.
- `images/`: bundled sample OCT scans.
- `t-SNE/`: pre-rendered t-SNE visualizations.
- `normal_center.npy` and `sadvt_sepia_summary.csv`: SEPIA calibration artifacts.
- `GPT-5/`: static report examples and generated report cache.
- `uploads/`: generated uploaded-image examples.

## Supporting Research Files

### `research/`

Historical and reproducibility scripts. These are useful for understanding how the app artifacts were created, but they are not needed to run the Flask demo.

- `classifier_training/`: SA-DVT classifier training experiments.
- `segmentation_training/`: Swin-UNet model definition, training, and evaluation scripts.
- `sepia_analysis/`: SEPIA scoring and evaluation scripts.
- `gpt_report_experiments/`: earlier standalone GPT report prototypes.
- `visualization/`: t-SNE visualization generation script.

## Documentation And Setup

### `docs/`

Project notes and legacy references.

- `structure.md`: this file.
- `requirements-legacy.txt`: frozen pip-style dependency reference from an earlier environment. The canonical dependency source is `pyproject.toml` plus `uv.lock`.

### `pyproject.toml` and `uv.lock`

These define the Python dependency environment used by the current app.

## What Judges Should Run

```powershell
uv sync
.venv\Scripts\python.exe app.py
```

Then open `http://127.0.0.1:5000`.

GPT report generation requires `OPENAI_API_KEY`. All other dashboard features should load from bundled artifacts and local models.
