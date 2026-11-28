"""Live CEVR-Net architecture demonstration on reference X-rays and abstract patterns.
All outputs are untrained numerical examples, not medical predictions.
"""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from verisight import CEVRNet, RecoveryRouter, utilities, route, stress, ACTIONS, TRANSITIONS
ROOT=Path(__file__).resolve().parent
WARNING = "UNTRAINED RANDOM WEIGHTS. For architecture demonstration only."
REFERENCE_XRAYS = {
    "h0001": {
        "image": "health/h0001.png",
        "dataset": "TBX11K",
        "category": "Healthy",
        "project_split": "primary_train",
    },
    "s2989": {
        "image": "sick/s2989.png",
        "dataset": "TBX11K",
        "category": "Sick, non-TB",
        "project_split": "primary_train",
    },
    "tb0221": {
        "image": "tb/tb0221.png",
        "dataset": "TBX11K",
        "category": "Active TB",
        "project_split": "primary_train",
    },
}
INTERVENTIONS = ("original", "context", "evidence", "control")

def synthetic_pattern(case='rings',size=512):
    y,x=np.mgrid[-1:1:complex(size),-1:1:complex(size)]
    rng=np.random.default_rng({'rings':7,'gradient':13,'checker':21}[case])
    if case=='rings': a=.45+.18*np.cos(17*np.sqrt((x+.18)**2+(y-.13)**2))
    elif case=='gradient': a=.50+.25*x+.13*np.sin(9*y)
    else: a=.45+.16*np.sin(15*x)*np.cos(15*y)
    return np.clip(a+rng.normal(0,.025,a.shape),0,1).astype('float32')

class DemoModel:
    def __init__(self,device='cpu'):
        self.dev=torch.device(device)
        if self.dev.type=='cpu': torch.set_num_threads(min(torch.get_num_threads(),4))
        self.cfg=json.loads((ROOT/'weights/config.json').read_text())
        if self.cfg['status']!='random_untrained': raise ValueError('This demo is restricted to the random-weight bundle.')
        self.model=CEVRNet(False)
        self.router=RecoveryRouter(520)
        self.model.load_state_dict(torch.load(ROOT/'weights/cevr_random.pt',map_location='cpu',weights_only=True))
        self.router.load_state_dict(torch.load(ROOT/'weights/router_random.pt',map_location='cpu',weights_only=True))
        self.model.to(self.dev).eval();self.router.to(self.dev).eval()

    def run(self,case='rings',challenge=None):
        image = synthetic_pattern(case, self.cfg["size"])
        result, rendered_image, loc = self._run_image(image, challenge, self.cfg["fn_cost"])
        result.update(synthetic_case=case, synthetic_challenge=challenge)
        return result, rendered_image, loc

    def run_reference(self, scan, challenge=None, *, fn_cost=None, include_features=False):
        if scan not in REFERENCE_XRAYS:
            raise ValueError("Choose a bundled TBX11K reference image.")
        with Image.open(ROOT / "assets" / "tbx11k" / f"{scan}.png") as source:
            size = self.cfg["size"]
            image = np.asarray(
                source.convert("L").resize((size, size), Image.Resampling.BILINEAR),
                dtype=np.float32,
            ) / 255
        cost = self.cfg["fn_cost"] if fn_cost is None else fn_cost
        result, rendered_image, loc = self._run_image(image, challenge, cost, include_features)
        result.update(reference_xray=REFERENCE_XRAYS[scan].copy(), pixel_stress=challenge)
        return result, rendered_image, loc

    @torch.inference_mode()
    def _run_image(self, image, challenge, fn_cost, include_features=False):
        if challenge not in (None, "border", "marker"):
            raise ValueError("Invalid challenge")
        x = torch.from_numpy(image)[None, None].repeat(1, 3, 1, 1).to(self.dev)
        if challenge:
            x = stress(x, challenge)

        output = self.model(x)
        features = output["f"]
        scores = dict(zip(INTERVENTIONS, output["verification_scores"][0].tolist()))
        data = {key: output[key].cpu().numpy() for key in ("logits", "router_features", "signature")}
        thresholds = self.cfg["thresholds"]
        gate = self.cfg["gate"]
        utility, probability = utilities(self.router, data, thresholds, "router_features", self.dev, fn_cost)
        prediction, score, chosen = route(data, thresholds, utility, gate)
        signals = (
            "context_sensitivity", "evidence_dependence", "control_adjusted_dependence",
            "stability_difference", "map_mean", "map_max",
        )
        result = {
            "status": "random_untrained",
            "warning": WARNING,
            "predict": {
                "initial_binary_output": int(data["logits"][0, 0] >= thresholds[0]),
                "action_logits": dict(zip(ACTIONS, map(float, data["logits"][0]))),
                "feature_shape": list(features.shape),
                "localization_shape": list(output["loc"].shape),
            },
            "challenge": {
                "intervention_scores": scores,
                "reliability_signature": dict(zip(signals, map(float, data["signature"][0]))),
                "router_input_dimension": int(output["router_features"].shape[1]),
            },
            "correct": {
                "chosen_action": ACTIONS[int(chosen[0])],
                "final_binary_output": int(prediction[0]),
                "final_decision_score": float(score[0]),
                "fn_cost": float(fn_cost),
                "utility_gate": float(gate),
                "action_thresholds": dict(zip(ACTIONS, thresholds)),
                "action_utilities": dict(zip(ACTIONS[1:], map(float, utility[0]))),
                "transition_probabilities": {
                    action: dict(zip(TRANSITIONS, map(float, probability[0, i])))
                    for i, action in enumerate(ACTIONS[1:])
                },
            },
            "benchmark_metrics": None,
        }
        if include_features:
            result["challenge"]["feature_grid"] = {
                "mean_activation": features[0].abs().mean(dim=0).tolist(),
                "weights": {
                    key: weight[0, 0].tolist()
                    for key, weight in zip(INTERVENTIONS[1:], output["verification_weights"])
                },
            }
        loc = F.interpolate(output["loc"].sigmoid(), size=x.shape[-2:], mode="bilinear", align_corners=False)
        return result, x[0, 0].cpu().numpy(), loc[0, 0].cpu().numpy()


def save_run(model, case, challenge, out, *, xray=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if xray:
        result, image, loc = model.run_reference(xray, challenge)
        image_name = "xray_input.png"
    else:
        result, image, loc = model.run(case, challenge)
        image_name = "synthetic_input.png"
    (out / "case.json").write_text(json.dumps(result, indent=2) + "\n")
    Image.fromarray((image * 255).astype("uint8")).save(out / image_name)
    Image.fromarray((loc * 255).astype("uint8")).save(out / "untrained_activation_map.png")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=WARNING)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--case", choices=["rings", "gradient", "checker"], default="rings")
    inputs.add_argument("--xray", choices=REFERENCE_XRAYS)
    parser.add_argument("--challenge", choices=["border", "marker"])
    parser.add_argument("--out", type=Path, default=ROOT / "demo_output")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    print(json.dumps(save_run(DemoModel(args.device), args.case, args.challenge, args.out, xray=args.xray), indent=2))
