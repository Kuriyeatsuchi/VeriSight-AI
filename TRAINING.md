# VeriSight AI — CEVR-Net (private research prototype)
Predict → Challenge → Correct. For retrospective educational experiments on TBX11K only; not for clinical screening or diagnosis. No trained weights or clinical results are included.

## Setup (macOS Apple Silicon)
Use Python 3.11 or 3.12. Keep this directory private if considering patent protection. Put the extracted dataset anywhere locally; `--root` must point directly to the directory containing `health/`, `sick/`, and `tb/` (often `imgs/`). The supplied manifest already includes the labels, normalized active-TB boxes, and fixed splits. No XML parsing is required at training time.

```bash
cd VeriSight
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python verisight.py --root "/path/to/TBX11K/imgs" --audit-only
python verisight.py --root "/path/to/TBX11K/imgs" --device mps --batch 8 --epochs 15
```

First run downloads ImageNet ResNet-18 weights via torchvision. `--no-pretrained` uses random weights (not equivalent). If memory is limited use `--batch 4` (avoid batch size 1) or `--size 256` for a faster pilot; report the actual resolution. `--epochs 3 --router-epochs 10` is a quick exploratory run, not a final result. Use a different `--out` for each configuration. If training completed but evaluation failed, `--reuse-primary` reloads both best checkpoints; preserve the original data, resolution, model settings and seed. Do not repeatedly tune on the final test set. On unsupported MPS operations try `PYTORCH_ENABLE_MPS_FALLBACK=1` before the command, or `--device cpu`.

## Data protocol
- 3,898 primary training (298 positives), 1,624 router training (124 positives), 974 calibration (74 positives), 1,764 held-out test (164 positives).
- Negative = healthy or sick non-TB; positive = active or mixed active/obsolete. Exclude obsolete-only, empty TB annotations and external extras. The official labeled validation list serves as a held-out test; official hidden-label test unused.
- The included manifest was derived from the uploaded annotation archive. Box normalization assumes PNG is a full-frame resize; only one sample was available for visual inspection. Box masks are coarse localization targets, not pixel-exact lesion segmentations.
- Audit checks existence, readability, and identical grayscale fingerprints after a fixed resize. It stops rather than silently dropping duplicates. This cannot establish patient independence, all near-duplicates, or site independence. If audit fails, correct the data before training; do not skip the check.

## Implementation
- Predict: full-image ResNet-18, global classification, lesion map, two alternative classification heads. Weighted BCE, box BCE/Dice, peripheral feature invariance, and area-matched evidence-suppression loss. Boxes only used for training losses.
- Challenge: feature-space perturbation of peripheral features and predicted evidence, area-matched shifted control, stability difference, map statistics, entropy. The shifted control can overlap actual disease, and peripheral features are not guaranteed irrelevant. These are model sensitivity tests, not causal clinical verification.
- Correct: router predicts 5 transition classes for each of two alternative actions. Initial decision conditions the feasible outcomes. Retain has zero utility. FN cost defaults to 3 versus FP cost 1; these are illustrative validation design weights, not clinical costs. Thresholds calibrated at 90% specificity by default; gate tuned on calibration, with a retain-all option. No test labels used for routing. All alternatives are computed from shared features; this is action selection, not measured compute savings. Explicit abstention is not implemented in this minimal version; retain does not imply clinical safety. No automatic clinical decisions.
- Comparison: independent ResNet-18, CEVR primary head, each alternative alone, confidence-guided review, no-verification router, no-verification router with matched review count, full VeriSight. No-verification router still has global visual features and initial confidence. Confidence baseline uses same number of selected cases and a fixed alternative chosen on calibration. Retrospective matched-specificity ROC is descriptive on test, not a deployment threshold. Report observed sensitivity and specificity with locked thresholds too. Synthetic border and corner-marker perturbations are stress tests, not evidence of cross-hospital generalization.

## Outputs
`runs/verisight/` includes checkpoints, `config.json`, `results.json` (all models, original and two challenges), and `test_predictions.csv` (case-by-case initial/final prediction, action and verification signals). Transition counts in comparisons are relative to CEVR's primary head, not each model's own initial prediction. Report FN→TP and TP→FN together, and FP→TN and TN→FP together. The final score is a threshold-centered logit, not a calibrated probability. No performance is guaranteed. If no errors are recovered, report that honestly.

Inspect one real held-out case AFTER training. Choose its relative path from `test_predictions.csv`:
```bash
python inspect_case.py --root "/path/to/TBX11K/imgs" --image "tb/REPLACE_WITH_TEST_FILENAME.png" --output case_output
```
Add `--challenge marker` or `--challenge border` for synthetic challenge. Saves original/challenged image, localization heatmap, overlay and a JSON record for a future demo. Not a website. Only accepts manifest held-out records, not new patient images.

Validation here: source compile, synthetic tensor forward/backward and CPU mini end-to-end pipeline using random synthetic images. Real data training, MPS runtime, ImageNet download and clinical performance have not been tested here. Do not present synthetic test outputs as research results. Document actual AI assistance and your own work in the competition materials.
