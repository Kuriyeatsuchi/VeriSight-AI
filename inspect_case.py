"""Inspect a labeled held-out TBX11K example, never a new patient scan."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from verisight import CEVRNet,RecoveryRouter,TBData,load_manifest,device_for,utilities,route,ACTIONS,TRANSITIONS,stress

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--run',type=Path,default=Path('runs/verisight'));p.add_argument('--manifest',type=Path,default=Path(__file__).with_name('verisight_data_manifest.json'));p.add_argument('--image',required=True,help='Relative path of a held-out image from manifest');p.add_argument('--challenge',choices=['border','marker']);p.add_argument('--device',default='auto');p.add_argument('--output',type=Path,default=Path('case_output'));a=p.parse_args()
    cfg=json.loads((a.run/'config.json').read_text());dev=device_for(a.device); records=[r for r in load_manifest(a.manifest)['test'] if r['image']==a.image]
    if not records: p.error('Choose an included held-out image from manifest/test_predictions.csv.')
    model=CEVRNet(False);model.load_state_dict(torch.load(a.run/'cevr.pt',map_location='cpu',weights_only=True));model.to(dev).eval();router=RecoveryRouter(520);router.load_state_dict(torch.load(a.run/'router.pt',map_location='cpu',weights_only=True));router.to(dev).eval()
    x,y,_,_=TBData(records,a.root,cfg['size'])[0];x=x.unsqueeze(0).to(dev)
    with torch.no_grad():
        if a.challenge: x=stress(x,a.challenge)
        o=model(x); data={k:o[k].cpu().numpy() for k in ['logits','router_features','signature']}; u,prob=utilities(router,data,cfg['thresholds'],'router_features',dev,cfg['fn_cost']); pred,score,chosen=route(data,cfg['thresholds'],u,cfg['gate']); loc=F.interpolate(o['loc'].sigmoid(),size=x.shape[-2:],mode='bilinear',align_corners=False)[0,0].cpu().numpy(); img=x[0,0].cpu().numpy()
    a.output.mkdir(parents=True,exist_ok=True); Image.fromarray((img*255).astype('uint8')).save(a.output/'image.png'); Image.fromarray((loc*255).astype('uint8')).save(a.output/'evidence_map.png'); rgb=np.repeat(img[:,:,None],3,axis=2); color=np.zeros_like(rgb);color[:,:,0]=1;color[:,:,1]=.45;alpha=.45*loc[:,:,None];Image.fromarray(((rgb*(1-alpha)+color*alpha)*255).astype('uint8')).save(a.output/'evidence_overlay.png')
    report={'research_only':True,'image':a.image,'synthetic_challenge':a.challenge,'reference_label':int(y.item()),'initial_prediction':int(float(data['logits'][0,0])>=cfg['thresholds'][0]),'final_prediction':int(pred[0]),'chosen_action':ACTIONS[chosen[0]],'action_logits':dict(zip(ACTIONS,map(float,data['logits'][0]))),'action_utilities':dict(zip(ACTIONS[1:],map(float,u[0]))),'predicted_transition_probabilities':{ACTIONS[i+1]:dict(zip(TRANSITIONS,map(float,prob[0,i]))) for i in range(2)},'reliability_signature':dict(zip(['context_sensitivity','evidence_dependence','control_adjusted_dependence','stability_difference','map_mean','map_max'],map(float,data['signature'][0]))),'final_decision_score':float(score[0]),'note':'Raw scores and transition estimates are not clinically calibrated. The map is a learned localization map, not a segmentation or proof of reasoning.'}
    (a.output/'case.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
