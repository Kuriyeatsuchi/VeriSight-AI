# VeriSight AI

### Advancing trustworthy medical AI through evidence verification and adaptive error recovery

🥈 **Silver Award, WAICY 2026, High School AI Showcase Track (Global)**. The only Saudi team to medal in the track.

**Team:** Hassan Hamza Sultan & Yousef Emad Khairi Alsharif, Saudi Arabia 🇸🇦

**Live demo:** https://verisight-ai.streamlit.app

## Overview

Medical imaging AI can be confidently wrong when it relies on misleading visual context instead of disease evidence. VeriSight AI introduces **CEVR-Net** (Counterfactual Evidence Verification and Recovery Network), a framework that checks the evidence behind each prediction and learns when reassessing a case is likely to fix an error.

1. **Predict**: a shared ResNet-18 encoder produces a disease score and a localized evidence map, trained with lesion-level supervision.
2. **Challenge**: three controlled feature interventions (context suppression, evidence suppression, and a shifted control) build a 520-dimensional reliability representation.
3. **Correct**: a recovery network (520 → 64 → 32 → 10) estimates the benefit and harm of each corrective action, and a cost-sensitive policy reassesses only when the expected utility clears a calibrated threshold.

## Reported results

Tuberculosis screening proof of concept on TBX11K (8,260 eligible radiographs). Held-out test set: 1,764 images (164 TB / 1,600 non-TB).

| Model | Accuracy | Sensitivity | Specificity | AUROC |
|---|---|---|---|---|
| ResNet-18 baseline | 87.53 | 87.80 | 87.50 | 90.50 |
| CEVR primary | 98.98 | 93.90 | 99.50 | 98.00 |
| **VeriSight** | **99.26** | **96.95** | **99.50** | **98.90** |

Adaptive recovery halved missed TB cases at unchanged 99.50% specificity and reduced overall errors by 27.78%. These are team-reported research results, not a clinical validation. VeriSight is a research prototype and is not intended for diagnosis.

---

## Developer guide

### Run the Streamlit app
```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```
`app.py` opens the Reliability Workstation in English or Arabic. The Clinical Workspace provides zoom, brightness, contrast, and an activation display for three bundled TBX11K cases. The Reliability Lab compares image edits, visualizes the intervention weights, and explains the resulting score changes. The Recovery Explorer shows the candidate outputs, transition probabilities, and policy decision, with a JSON export for live cases. The Research Dashboard displays the separate team-reported experiments. Deploy on Streamlit Community Cloud with main file `app.py`.

**Model status: random, untrained weights. Educational architecture demonstration.**

The app runs the original architecture with seeded random weights. Its activations, scores, and routing decisions illustrate the mechanics of a forward pass. The team's reported held-out results appear in the Benchmark tab, including both recovered cases and new misses. Raw prediction logs and trained weights are unavailable for independent verification.

### Reference image attribution

The bundled cases are unmodified TBX11K images. All three appear in the VeriSight manifest's primary training split. The app creates stress-test edits in memory.

| Bundled case | TBX11K source | Source category |
|---|---|---|
| `h0001` | `health/h0001.png` | Healthy |
| `s2989` | `sick/s2989.png` | Sick, non-TB |
| `tb0221` | `tb/tb0221.png` | Active TB |

TBX11K by Yun Liu, Yu-Huan Wu, Yunfeng Ban, Huifang Wang, and Ming-Ming Cheng, Media Computing Lab at Nankai University. [Dataset and paper](https://mmcheng.net/tb/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

### Start here
Python 3.11 or 3.12 recommended. Open a terminal in the repository:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python demo_model.py --xray h0001 --out demo_output
python demo_model.py --case checker --challenge marker --out demo_challenged
```

On Windows use `.venv\Scripts\activate` rather than the `source` command. No training dataset or pretrained-weight download is needed for the demonstration. Dependency installation may require internet access. Default device is CPU; `--device mps` or `--device cuda` may work on supported setups but were not tested here.

`demo_output/case.json` contains the Predict, Challenge and Correct outputs. The X-ray run writes `xray_input.png` and `untrained_activation_map.png`. The synthetic smoke test writes `synthetic_input.png` and its activation map.

### Connect the model to your demo

```python
from demo_model import DemoModel

model = DemoModel(device='cpu')  # initialize once on server startup
result, image, activation_map = model.run_reference('h0001', challenge='marker')
print(result['predict'])
print(result['challenge'])
print(result['correct'])
```

The method returns a JSON-serializable dictionary and two 512×512 float NumPy arrays in [0,1]. Pass `include_features=True` to include the spatial activation and pooling weights in the trace. Both input modes accept `None`, `border`, or `marker` as the challenge. The synthetic smoke-test API is `model.run(case='rings')`, with `rings`, `gradient`, and `checker` available. `results/reported/benchmark_results.json` provides the benchmark tables and their provenance status.

#### Architecture outputs
- Predict: 512×16×16 deep feature map, 1×32×32 localization output, three action logits.
- Challenge: original/context/evidence/control scores, six reliability signals, 520-dimensional router features (512 pooled features, initial score, entropy, six signals).
- Correct: two five-class transition probability distributions, two action utilities, selected action and final decision score. The final score is not a calibrated probability. Thresholds in the random checkpoint config are illustrative, not learned.

### Files

| Path | Contents |
|---|---|
| `verisight.py` | Original full CEVR-Net, ResNet-18 baseline, verification, router, training, calibration and evaluation |
| `inspect_case.py` | Original held-out case inspection utility for real trained checkpoints |
| `app.py` | Streamlit workstation and navigation |
| `case_views.py`, `recovery_views.py`, `research_views.py` | Case inspection, verification, recovery and research pages |
| `docs/` | WAICY 2026 research-style summary |
| `demo_model.py` | Live architecture runner and JSON/image export for reference and synthetic inputs |
| `assets/tbx11k/` | Bundled reference X-rays with attribution above |
| `init_demo_weights.py` | Recreate seed-42 random checkpoints without training |
| `weights/` | Full random CEVR-Net and router state dictionaries, explicit uncalibrated config |
| `verisight_data_manifest.json` | Original fixed TBX11K splits, labels and normalized boxes |
| `results/reported/` | All four technical-report tables, confusion counts, recovery transitions, benchmark JSON, report PDF and confusion-matrix figure |
| `results/random_weight_smoke_test/` | Actual forward-pass outputs on two generated patterns, not benchmark evaluations |
| `make_reported_results.py` | Recreate the reported aggregate tables and JSON (not evaluation code) |
| `TRAINING.md` | Original setup, data audit, training and held-out evaluation instructions |
| `test_demo.py` | Smoke tests for reference and synthetic runs, routing controls and benchmark arithmetic |

### Moving to trained weights
Use `TRAINING.md` to audit the full local TBX11K dataset, train the original model and router, calibrate thresholds using the calibration split, and evaluate the held-out test data. The original script writes actual checkpoints, `config.json`, `results.json` and `test_predictions.csv` under your training run folder. Do not overwrite or relabel the demo checkpoint as trained. Real benchmark results can be verified only with the actual trained checkpoints and outputs. Use `inspect_case.py` on the fixed held-out set after training, and explicitly label the model as a research prototype. Raw test prediction logs and trained weights are not included in this repository.

### Validation and privacy
CPU forward passes for clean rings and marker-challenged checker patterns succeeded in the build environment (PyTorch 2.10.0+cpu, torchvision 0.25.0+cpu). Full training, external validation and GPU/MPS performance have not been tested with the demo package. No medical efficacy is established by these smoke tests.

## License

MIT. See `LICENSE`.
