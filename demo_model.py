"""Live CEVR-Net architecture demonstration on generated abstract patterns only.
All outputs are untrained numerical examples, not medical predictions.
"""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from verisight import CEVRNet,RecoveryRouter,utilities,route,stress,ACTIONS,TRANSITIONS
ROOT=Path(__file__).resolve().parent
WARNING='UNTRAINED RANDOM WEIGHTS — synthetic input; not medical predictions or benchmark results.'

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

    @torch.inference_mode()
    def run(self,case='rings',challenge=None):
        if challenge not in (None,'border','marker'): raise ValueError('Invalid challenge')
        size=self.cfg['size'];x=torch.from_numpy(synthetic_pattern(case,size))[None,None].repeat(1,3,1,1).to(self.dev)
        if challenge: x=stress(x,challenge)
        o=self.model(x); f=o['f']; m=o['m']; z=o['z']; head=self.model.global_head
        from verisight import pool,perimeter
        scores={'original':o['logits'][0,0].sigmoid().item(),'context':head(pool(f,perimeter(f))).sigmoid().item(),'evidence':head(pool(f,1-.95*m)).sigmoid().item(),'control':head(pool(f,1-.95*torch.roll(m,(f.shape[-2]//2,f.shape[-1]//2),(2,3)))).sigmoid().item()}
        data={k:o[k].cpu().numpy() for k in ['logits','router_features','signature']}
        u,p=utilities(self.router,data,self.cfg['thresholds'],'router_features',self.dev,self.cfg['fn_cost'])
        pred,score,chosen=route(data,self.cfg['thresholds'],u,self.cfg['gate'])
        result={'status':'random_untrained','warning':WARNING,'synthetic_case':case,'synthetic_challenge':challenge,'predict':{'initial_binary_output':int(data['logits'][0,0]>=0),'action_logits':dict(zip(ACTIONS,map(float,data['logits'][0]))),'feature_shape':list(f.shape),'localization_shape':list(o['loc'].shape)},'challenge':{'intervention_scores':scores,'reliability_signature':dict(zip(['context_sensitivity','evidence_dependence','control_adjusted_dependence','stability_difference','map_mean','map_max'],map(float,data['signature'][0]))),'router_input_dimension':int(o['router_features'].shape[1])},'correct':{'chosen_action':ACTIONS[int(chosen[0])],'final_binary_output':int(pred[0]),'final_decision_score':float(score[0]),'action_utilities':dict(zip(ACTIONS[1:],map(float,u[0]))),'transition_probabilities':{ACTIONS[i+1]:dict(zip(TRANSITIONS,map(float,p[0,i]))) for i in range(2)}},'benchmark_metrics':None}
        image=x[0,0].cpu().numpy(); loc=F.interpolate(o['loc'].sigmoid(),size=(size,size),mode='bilinear',align_corners=False)[0,0].cpu().numpy()
        return result,image,loc

def save_run(model,case,challenge,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    result,image,loc=model.run(case,challenge)
    (out/'case.json').write_text(json.dumps(result,indent=2)+'\n')
    Image.fromarray((image*255).astype('uint8')).save(out/'synthetic_input.png')
    Image.fromarray((loc*255).astype('uint8')).save(out/'untrained_activation_map.png')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=WARNING);p.add_argument('--case',choices=['rings','gradient','checker'],default='rings');p.add_argument('--challenge',choices=['border','marker']);p.add_argument('--out',type=Path,default=ROOT/'demo_output');p.add_argument('--device',default='cpu');a=p.parse_args();print(json.dumps(save_run(DemoModel(a.device),a.case,a.challenge,a.out),indent=2))
