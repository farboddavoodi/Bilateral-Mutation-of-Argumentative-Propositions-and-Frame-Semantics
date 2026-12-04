# Running the notebooks with repository-local data

## Quick dataset check (no GPU or Google Drive required)

Clone this project and open a terminal in the cloned repository:

```bash
python -m pip install pandas jupyterlab
python -m unittest discover -s tests -v
jupyter lab
```

Open `PerSRL_data_check.ipynb` to inspect the data and run the integrity checks without training a model. The same reader (`srl_data.py`) is used by all 26 notebooks that formerly loaded a private `davodi.json` or `davodi.csv`. It reads the bundled ZIP directly, verifies both SHA-256 checksums, validates alignment and returns the three columns expected by the legacy notebooks. No extraction, Drive mount, or private credentials are required. Open notebooks from inside the clone or set `SRL_REPO_ROOT` to its root. Set `SRL_PERSRL_ARCHIVE` only if you move the exact published ZIP.

## What this release reproduces

The published PerSRL reconstruction contains 32,729 annotation records and 19,466 distinct sentence texts. It matches the size and visible sentence and FrameNet annotation previews in archived notebook outputs. It is not proven identical to the lost historical file. The loader maps the ten PropBank codes confirmed in notebook previews and represents the remaining 33 as explicit `PB_CODE_*` categorical labels, without guessing their BIO meanings. The raw codes remain available in the archive. If a verified complete codebook is available, set `SRL_PROP_BANK_CODEBOOK` to the path of a JSON object mapping every numeric code (string) to its label. The outside code 5 must map to `O`.

Training on the reconstruction is a new run, not an exact reproduction of the manuscript's historical metrics. The original split membership is not verified; the notebooks retain their existing split procedures. The pre-update notebook outputs are preserved in Git history at commit `e623a5c58906a05818b96c9d4341e31069228003`. Outputs in the updated notebooks were cleared to avoid confusing historical results with new runs.

## English notebooks: additional inputs required

The exact paired EnSRL inputs are not bundled. The 12 English/mixed notebooks now expect the following directory layout instead of a private Google Drive:

```text
datasets/EnSRL/
  sentences/                         # original English PropBank prediction JSON files
  framenetdata-1.7/fndata-1.7/lu/      # licensed FrameNet 1.7 lexical-unit XML files
```

Alternatively set `SRL_ENGLISH_DATA_DIR` to the directory containing these two paths. Obtain the actual source inputs under their applicable access and licensing conditions. The reader explicitly checks that both inputs exist; it does not fabricate datasets or substitute the Persian data for the English data. Prediction files are read recursively and concatenated, so supplied files in nested subdirectories are included. The original code and English historical outputs remain in Git history. Public resource starting points: https://framenet.icsi.berkeley.edu/ and https://github.com/propbank.

## Model training

The data check only requires pandas. The original model notebooks have additional environment dependencies, GPU requirements, training time and (for some models) Hugging Face model access or local checkpoint configuration. The experimental `codes/` notebooks may require locally configured model checkpoints and output paths. The current update verifies dataset loading, not every model training run; no new performance results are asserted.

