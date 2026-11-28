"""Generate deterministic, UNTRAINED weights. No dataset or training is used."""
from pathlib import Path
import json
import torch
from verisight import CEVRNet,RecoveryRouter,seed_all,ACTIONS,TRANSITIONS
ROOT=Path(__file__).resolve().parent

def main():
    seed_all(42)
    out=ROOT/'weights';out.mkdir(exist_ok=True)
    torch.save(CEVRNet(pretrained=False).state_dict(),out/'cevr_random.pt')
    torch.save(RecoveryRouter(520).state_dict(),out/'router_random.pt')
    cfg={'status':'random_untrained','seed':42,'size':512,'thresholds':[0.,0.,0.],'gate':0.,'fn_cost':3.,'actions':ACTIONS,'transitions':TRANSITIONS,'thresholds_calibrated':False,'note':'Illustrative thresholds and utility cost; not suitable for medical predictions. No benchmark metrics correspond to these weights.'}
    (out/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
if __name__=='__main__': main()
