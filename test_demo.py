import json, math
from pathlib import Path

import numpy as np
from PIL import Image

from demo_model import DemoModel, REFERENCE_XRAYS
ROOT=Path(__file__).resolve().parent
m=DemoModel()
for case,ch in [('rings',None),('checker','marker')]:
    r,img,loc=m.run(case,ch)
    assert r['status']=='random_untrained' and r['benchmark_metrics'] is None
    assert r['predict']['feature_shape']==[1,512,16,16]
    assert r['predict']['localization_shape']==[1,1,32,32]
    assert r['challenge']['router_input_dimension']==520
    assert img.shape==loc.shape==(512,512)
    assert all(math.isfinite(v) for v in r['correct']['action_utilities'].values())
    for d in r['correct']['transition_probabilities'].values(): assert abs(sum(d.values())-1)<1e-5

scan = "h0001"
reference, original, original_map = m.run_reference(scan)
with Image.open(ROOT / "assets" / "tbx11k" / f"{scan}.png") as source:
    np.testing.assert_array_equal(original, np.array(source.convert("L"), dtype=np.float32) / 255)
assert reference["status"] == "random_untrained" and reference["benchmark_metrics"] is None
assert reference["reference_xray"]["project_split"] == "primary_train"
assert reference["pixel_stress"] is None
assert original.shape == original_map.shape == (512, 512)

for challenge, edit_width in [("marker", 16), ("border", 10)]:
    result, edited, _ = m.run_reference(scan, challenge)
    changed = edited != original
    assert changed.any() and result["pixel_stress"] == challenge
    if challenge == "marker":
        assert not changed[edit_width:, :].any() and not changed[:, edit_width:].any()
    else:
        assert not changed[edit_width:-edit_width, edit_width:-edit_width].any()

rerouted, _, rerouted_map = m.run_reference(scan, fn_cost=8)
np.testing.assert_array_equal(original_map, rerouted_map)
assert reference["challenge"] == rerouted["challenge"]
assert rerouted["correct"]["fn_cost"] == 8
assert reference["correct"]["action_utilities"] != rerouted["correct"]["action_utilities"]
assert reference["correct"]["transition_probabilities"] == rerouted["correct"]["transition_probabilities"]

manifest = json.loads((ROOT / "verisight_data_manifest.json").read_text())["splits"]
for case_id, metadata in REFERENCE_XRAYS.items():
    assert any(row["image"] == metadata["image"] for row in manifest[metadata["project_split"]])
    result, _, _ = m.run_reference(case_id, include_features=True)
    grid = result["challenge"]["feature_grid"]
    weights = {key: np.asarray(values) for key, values in grid["weights"].items()}
    assert np.shape(grid["mean_activation"]) == weights["context"].shape == (16, 16)
    assert np.count_nonzero(weights["context"] == 0) == 60
    assert np.all(weights["context"][1:-1, 1:-1] == 1)
    np.testing.assert_array_equal(weights["control"], np.roll(weights["evidence"], (8, 8), axis=(0, 1)))

b=json.loads((ROOT/'results/reported/benchmark_results.json').read_text())
for cm,metrics in zip(b['tables']['confusion_counts'],b['tables']['screening_performance']):
    tn,fp,fn,tp=(cm[k] for k in ('TN','FP','FN','TP'))
    assert cm['total']==1764 and tp+fn==164 and tn+fp==1600
    for actual,key in [(100*(tp+tn)/1764,'accuracy_pct'),(100*tp/(tp+fn),'sensitivity_pct'),(100*tn/(tn+fp),'specificity_pct')]: assert abs(actual-metrics[key])<0.006
for row in b['tables']['adaptive_recovery']:
    assert abs(100*(row['fixed']-row['new_errors'])/row['initial_errors']-row['net_reduction_pct'])<.006
print("PASS: synthetic and TBX11K forward passes, pixel stress bounds, routing control, and reported-table arithmetic.")
