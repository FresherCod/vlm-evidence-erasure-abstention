# Missing evidence or generic image damage? Code and derived data

This repository accompanies the manuscript *"Missing evidence or generic image damage? Testing abstention detectors of vision-language models with controlled text erasure on Vietnamese and English infographics"* (submitted to the Journal of Electronic Imaging).

**The study, in short.** For each question on an infographic, the printed answer is erased (E1) and, as a matched control, a different text region of the same size is erased (E2). Separately, the visual-token budget is lowered (D1, D2). The original image is C0, and Q0 is the question without the image. The study tests whether abstention detectors respond to the missing evidence or to any damage to the image. Two detector types are compared: a linear probe on the prompt hidden state (P1), and the best output-based signal chosen on training data (OUT). The setup covers four open vision-language models on ViInfographicVQA (Vietnamese) and InfographicVQA (English), under two pre-registered protocols.

**No images are included.** The licence of the ViInfographicVQA images is not clearly stated, and InfographicVQA is distributed through the Robust Reading Competition portal under its own terms. Obtain both datasets from their original sources. The erased images can then be rebuilt with `code/src/evabst/erase.py` and the coordinates in `data_derived/`. The `orig_sha`, `e1_sha` and `e2_sha` fields let you check that a rebuilt image matches the one used.

## Contents

| Folder | What it holds |
|---|---|
| `code/src/evabst/` | OCR-based answer location and erasure (`erase.py`, `erase_lang.py`), VLM signal extraction (`vlmsig.py`, `vlmsig2.py`), pipeline |
| `code/scripts/` | Locked analysis scripts (`analyze_main.py` for protocol v1, `analyze_v2.py` for protocol v2), notebook builders, dry runs on synthetic data, table/figure scripts, `export_per_question.py` |
| `code/tests/` | Unit tests, including end-to-end tests of both analysis scripts on synthetic outputs with planted effects |
| `notebooks/` | Kaggle notebooks exactly as run (no outputs). Each embeds the locked code and checks its SHA-256 |
| `protocols/` | Protocol v1 and v2 with their lock files (SHA-256 of every locked file) and the deviation log. **Written in Vietnamese** |
| `results/` | Analysis outputs (`analysis_main_v1.json`, `analysis_v2_full_20261212.json`) and run logs. All tables and figures of the paper are computed from these |
| `data_derived/per_question_scores.csv` | One row per evaluated question and analysis cell. For each condition (C0, E1, E2, D1, D2, Q0): exact match, ANLS, refusal flag, P1 score and OUT score; plus the image file name, answer type, validity and main-population flag |
| `data_derived/erase_records_*.json` | For each candidate question: answer and control boxes (pixel coordinates, x0 y0 x1 y1), area ratio, verification flags, usability, and SHA-256 of the original and erased images |
| `MANIFEST.sha256` | SHA-256 of every file in this release |

Question and answer texts are not included; questions are identified by the datasets' own question ids. Model output texts and hidden states are not included either.

## Reproducing the numbers

- AUROCs in the paper can be recomputed directly from `per_question_scores.csv`, using the rows with `primary = 1` and the image as the resampling unit for confidence intervals.
- `export_per_question.py` regenerated this file from the raw model outputs with the locked analysis code. It also checked that AUROC(P1 | E1 vs E2) and AUROC(OUT | E1 vs E2) match `results/analysis_v2_full_20261212.json` exactly.
- Software used for the analyses: Python 3.14.10, NumPy 2.5.4, SciPy 1.18.1, scikit-learn 1.9.1.
- Software used in the Kaggle runs: Python 3.13.16, PyTorch 2.11.0, Transformers 5.20.2, EasyOCR 1.7.2.

## Licence

Code: MIT. Derived data: CC BY 4.0. See `LICENSE`.

## Citation

See `CITATION.cff`. Archived on Zenodo: https://doi.org/10.5281/zenodo.25413544 (version 1.0.0).
