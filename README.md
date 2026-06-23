# RetinaScope

RetinaScope is a Flask web app for OCT retinal image analysis. It combines a PyTorch disease classifier, Swin-UNet layer segmentation, SEPIA severity scoring, t-SNE visualization, and optional GPT clinical report generation in one browser dashboard.

## Features

- Classifies OCT scans as `CNV`, `DME`, `DRUSEN`, or `NORMAL`.
- Segments retinal layers and renders a colored overlay.
- Computes SEPIA severity from the classifier embedding distance to a normal reference center.
- Displays t-SNE neighborhood visualizations for bundled sample scans.
- Generates structured clinical reports when `OPENAI_API_KEY` is configured.

## Run Locally

Install dependencies with uv:

```powershell
uv sync
```

Run the Flask app:

```powershell
.venv\Scripts\python.exe app.py
```

Open:

```text
http://127.0.0.1:5000
```

GPT report generation is optional. To enable it, create a `.env` file in the project root:

```text
OPENAI_API_KEY=your_api_key_here
```

The dashboard still runs without an API key; only live GPT report generation is disabled.

## Project Structure

```text
Archive/
|-- app.py
|-- retinascope/
|-- research/
|-- docs/
|-- pyproject.toml
`-- uv.lock
```

- `app.py` is the small launcher used to start the demo.
- `retinascope/` contains the Flask app, templates, model checkpoints, sample OCT images, SEPIA calibration data, t-SNE images, and GPT report helper.
- `research/` contains historical training, analysis, and prototype scripts. These are not required to run the web app.
- `docs/` contains project structure notes and legacy dependency reference material.
- `pyproject.toml` and `uv.lock` define the reproducible Python environment.

## Model Pipeline

1. The frontend uploads or selects an OCT image.
2. The backend preprocesses the image into grayscale and speckle-aware features.
3. The SA-DVT classifier predicts disease probabilities.
4. The Swin-UNet segmenter predicts retinal layer masks.
5. SEPIA maps embedding distance from normal retinal scans to a severity band.
6. GPT report generation, when configured, creates a structured clinical summary with biomarkers and ROI metadata.

## Notes For Judges

- The live demo is the Flask application in `retinascope/`, started by `app.py`.
- Bundled model and data artifacts are included so the app can run locally.
- `research/` is provided for project history and reproducibility, but judging the app does not require running those scripts.
- Current `retinascope/uploads/` and `retinascope/GPT-5/cache/` contents are generated demo artifacts.
