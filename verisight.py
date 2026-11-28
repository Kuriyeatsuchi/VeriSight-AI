"""VeriSight / CEVR-Net: retrospective TBX11K research prototype, not clinical software."""
import argparse, hashlib, json, math, random, time
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet18, ResNet18_Weights
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, brier_score_loss

SPLITS = ('primary_train','recovery_train','calibration','test')
ACTIONS = ('retain','evidence_focus','context_suppressed')
# Classes for the router, always conditional on the original decision.
TRANSITIONS = ('unchanged','FN_to_TP','FP_to_TN','TP_to_FN','TN_to_FP')
MEAN = torch.tensor([.485,.456,.406]).view(1,3,1,1)
STD = torch.tensor([.229,.224,.225]).view(1,3,1,1)

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

def device_for(name):
    if name != 'auto': return torch.device(name)
    if torch.cuda.is_available(): return torch.device('cuda')
    if torch.backends.mps.is_available(): return torch.device('mps')
    return torch.device('cpu')

def load_manifest(path):
    m=json.loads(Path(path).read_text())['splits']; seen=set()
    for split in SPLITS:
        for r in m[split]:
            p=r['image']; assert p not in seen, f'Duplicate path: {p}'; seen.add(p)
            assert r['label'] in (0,1) and bool(r['boxes'])==bool(r['label'])
            for x0,y0,x1,y1 in r['boxes']:
                assert 0<=x0<x1<=1 and 0<=y0<y1<=1, (p,r['boxes'])
    return m

def audit(m,root,full=True):
    hashes={}; missing=[]; broken=[]; duplicates=[]
    for s in SPLITS:
        for r in m[s]:
            p=root/r['image']
            if not p.is_file(): missing.append(str(p)); continue
            if full:
                try:
                    with Image.open(p) as im:
                        im=im.convert('L'); h=hashlib.sha256(im.resize((256,256),Image.Resampling.BILINEAR).tobytes()).hexdigest()
                    if h in hashes: duplicates.append((hashes[h],(s,r['image'])))
                    else: hashes[h]=(s,r['image'])
                except Exception as e: broken.append((str(p),str(e)))
    print('Manifest counts:', {s:dict(Counter(r['label'] for r in m[s])) for s in SPLITS})
    print(f'Missing={len(missing)}, unreadable={len(broken)}, matching image hashes={len(duplicates)}')
    if missing: print('First missing:',missing[:5])
    if broken: print('First unreadable:',broken[:5])
    if duplicates: print('First matching pairs:',duplicates[:10])
    # Do not silently remove duplicates or modify the locked evaluation set.
    if missing or broken or duplicates: raise SystemExit('Data audit failed. Resolve reported paths/duplicates before training.')
    print('Audit passed. Patient IDs and near-duplicate checks are not established by this audit.')

class TBData(Dataset):
    def __init__(self, records, root, size, augment=False):
        self.records=records; self.root=root; self.size=size; self.augment=augment
    def __len__(self): return len(self.records)
    def __getitem__(self,i):
        r=self.records[i]
        with Image.open(self.root/r['image']) as im: im=im.convert('L').resize((self.size,self.size),Image.Resampling.BILINEAR)
        x=np.array(im,dtype=np.float32)/255
        mask=np.zeros((self.size,self.size),np.float32)
        for x0,y0,x1,y1 in r['boxes']:
            mask[math.floor(y0*self.size):math.ceil(y1*self.size), math.floor(x0*self.size):math.ceil(x1*self.size)]=1
        if self.augment:
            if random.random()<.5: x=x[:,::-1].copy(); mask=mask[:,::-1].copy()
            x=np.clip(x*random.uniform(.9,1.1)+random.uniform(-.035,.035),0,1)
        return torch.from_numpy(x).unsqueeze(0).repeat(3,1,1),torch.tensor(r['label'],dtype=torch.float32),torch.from_numpy(mask).unsqueeze(0),r['image']

def loader(records,root,args,train=False):
    return DataLoader(TBData(records,root,args.size,train),batch_size=args.batch,shuffle=train,num_workers=args.workers,pin_memory=False)

def normalize(x): return (x-MEAN.to(x))/STD.to(x)

def perimeter(f):
    mask=torch.ones_like(f[:,:1]); mask[:,:,0,:]=0; mask[:,:,-1,:]=0; mask[:,:,:,0]=0; mask[:,:,:,-1]=0
    return mask

def pool(f,w=None):
    if w is None: return f.mean((2,3))
    return (f*w).sum((2,3))/w.sum((2,3)).clamp_min(1e-5)

class CEVRNet(nn.Module):
    def __init__(self,pretrained=True):
        super().__init__(); r=resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.stem=nn.Sequential(r.conv1,r.bn1,r.relu,r.maxpool,r.layer1,r.layer2,r.layer3)
        self.deep=r.layer4
        self.loc=nn.Sequential(nn.Conv2d(256,64,3,padding=1),nn.ReLU(),nn.Conv2d(64,1,1))
        self.global_head=nn.Linear(512,1); self.evidence_head=nn.Linear(512,1); self.context_head=nn.Linear(512,1)
    def encode(self,x):
        h=self.stem(normalize(x)); return self.deep(h),self.loc(h)
    def forward(self,x,verify=True):
        f,loc=self.encode(x); z=pool(f)
        # Detach masks in the alternative heads to keep localization supervised by boxes.
        m=F.interpolate(loc.sigmoid().detach(),size=f.shape[-2:],mode='bilinear',align_corners=False)
        edge=perimeter(f)
        p0=self.global_head(z).squeeze(1)
        pe=self.evidence_head(pool(f,.05+m)).squeeze(1)
        pc=self.context_head(pool(f,edge)).squeeze(1)
        out={'logits':torch.stack([p0,pe,pc],1),'loc':loc,'f':f,'z':z,'m':m}
        if verify:
            # Counterfactual feature tests use the SAME original classifier, not alternate heads.
            # Rolled mask is a mass-matched control, not guaranteed pathology-free.
            q0=p0.sigmoid()
            qc=self.global_head(pool(f,edge)).squeeze(1).sigmoid()
            evidence_weight=1-.95*m
            qe=self.global_head(pool(f,evidence_weight)).squeeze(1).sigmoid()
            shifted=torch.roll(m,shifts=(f.shape[-2]//2,f.shape[-1]//2),dims=(2,3))
            control_weight=1-.95*shifted
            qr=self.global_head(pool(f,control_weight)).squeeze(1).sigmoid()
            # Stability across left/right halves of the border intervention.
            left=edge.clone(); left[:,:,:,left.shape[-1]//2:]=1
            right=edge.clone(); right[:,:,:,:right.shape[-1]//2]=1
            ql=self.global_head(pool(f,left)).squeeze(1).sigmoid(); qrt=self.global_head(pool(f,right)).squeeze(1).sigmoid()
            entropy=-(q0.clamp(1e-6,1-1e-6)*q0.clamp(1e-6,1-1e-6).log()+(1-q0).clamp(1e-6,1-1e-6)*(1-q0).clamp(1e-6,1-1e-6).log())
            sig=torch.stack([(q0-qc).abs(),q0-qe,qr-qe,(ql-qrt).abs(),m.mean((1,2,3)),m.amax((1,2,3))],1)
            base=torch.cat([z,q0[:,None],entropy[:,None]],1)
            out['base']=base; out['signature']=sig; out['router_features']=torch.cat([base,sig],1)
            out['verification_scores']=torch.stack([q0,qc,qe,qr],1)
            out['verification_weights']=(edge,evidence_weight,control_weight)
        return out

class Baseline(nn.Module):
    def __init__(self,pretrained=True):
        super().__init__(); self.net=resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None); self.net.fc=nn.Linear(512,1)
    def forward(self,x): return self.net(normalize(x)).squeeze(1)

def primary_loss(model,out,y,mask,pw):
    logits=out['logits']; f=out['f']; loc=out['loc']
    cls=F.binary_cross_entropy_with_logits(logits,y[:,None].expand_as(logits),pos_weight=pw)
    target=F.adaptive_max_pool2d(mask,loc.shape[-2:]); pred=loc.sigmoid()
    bce=F.binary_cross_entropy_with_logits(loc,target,pos_weight=loc.new_tensor(3.0))
    dice=1-(2*(pred*target).sum((1,2,3))+1)/((pred+target).sum((1,2,3))+1)
    localization=bce+dice.mean()
    context=model.global_head(pool(f,perimeter(f))).squeeze(1)
    invariance=(logits[:,0].sigmoid()-context.sigmoid()).square().mean()
    # Train-only bounding box suppression compared to area-matched control.
    gt=F.adaptive_max_pool2d(mask,f.shape[-2:]); control=torch.roll(gt,(f.shape[-2]//2,f.shape[-1]//2),(2,3))
    erased=model.global_head(pool(f,1-.95*gt)).squeeze(1)
    control_logits=model.global_head(pool(f,1-.95*control)).squeeze(1)
    dep=(F.relu(.15-(control_logits-erased))*y).sum()/y.sum().clamp_min(1)
    return cls+.5*localization+.5*invariance+.1*dep

def fit_primary(model,train,cal,args,dev,outpath,baseline=False):
    model.to(dev); opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
    best=-1.; pw=torch.tensor(args.pos_weight,device=dev)
    for epoch in range(args.epochs):
        model.train(); total=0.; n=0; start=time.time()
        for x,y,mask,_ in train:
            x,y,mask=x.to(dev),y.to(dev),mask.to(dev); opt.zero_grad(set_to_none=True)
            if baseline: loss=F.binary_cross_entropy_with_logits(model(x),y,pos_weight=pw)
            else: loss=primary_loss(model,model(x,verify=False),y,mask,pw)
            loss.backward(); opt.step(); total+=loss.item()*len(y); n+=len(y)
        d=collect(model,cal,dev,baseline=baseline)
        scores=d['logits']; auc=roc_auc_score(d['y'],scores if baseline else scores[:,0]); print(f'{outpath.stem} epoch {epoch+1}/{args.epochs} loss={total/n:.4f} calibration AUROC={auc:.4f} seconds={time.time()-start:.1f}',flush=True)
        if auc>best:
            best=auc; torch.save(model.state_dict(),outpath)
    model.load_state_dict(torch.load(outpath,map_location=dev,weights_only=True)); return model

def stress(x,kind):
    # Synthetic perturbations, not validated clinical acquisition changes.
    x=x.clone(); h,w=x.shape[-2:]; b=max(1,min(h,w)//48)
    if kind=='border':
        x[:,:,:b,:]=.85; x[:,:,-b:,:]=.85; x[:,:,:,:b]=.85; x[:,:,:,-b:]=.85
    elif kind=='marker':
        # deterministic checker pattern restricted to top-left 3% of image
        k=max(2,min(h,w)//32); yy,xx=torch.meshgrid(torch.arange(k,device=x.device),torch.arange(k,device=x.device),indexing='ij')
        x[:,:,:k,:k]=((xx+yy)%2).to(x.dtype)
    return x

@torch.no_grad()
def collect(model,dl,dev,baseline=False,challenge=None):
    model.eval(); result={}; paths=[]
    for x,y,mask,p in dl:
        x=x.to(dev); x=stress(x,challenge) if challenge else x
        if baseline: vals={'logits':model(x)}
        else:
            o=model(x); vals={k:o[k] for k in ('logits','base','signature','router_features')}
        vals['y']=y
        for k,v in vals.items(): result.setdefault(k,[]).append(v.detach().cpu().numpy())
        paths.extend(p)
    return {**{k:np.concatenate(v) for k,v in result.items()},'paths':paths}

def threshold(y,s,target):
    # Threshold uses only calibration negatives. Ties are handled conservatively.
    neg=np.sort(s[y==0]); k=int(math.ceil(target*len(neg)))-1; return float(np.nextafter(np.float64(neg[max(0,k)]),np.inf))

def decisions(logits,thresholds): return logits.astype(np.float64)>=np.asarray(thresholds,dtype=np.float64)

def transition_targets(y,d):
    a=d[:,0,None]; b=d[:,1:]; yy=y[:,None].astype(bool)
    out=np.zeros(b.shape,np.int64)
    out[(~a)&b&yy]=1; out[a&(~b)&(~yy)]=2; out[a&(~b)&yy]=3; out[(~a)&b&(~yy)]=4
    return out

class RecoveryRouter(nn.Module):
    def __init__(self,dim):
        super().__init__(); self.register_buffer('mean',torch.zeros(dim)); self.register_buffer('scale',torch.ones(dim))
        self.net=nn.Sequential(nn.Linear(dim,64),nn.ReLU(),nn.Dropout(.15),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,10))
    def forward(self,x,d0):
        l=self.net((x-self.mean)/self.scale).reshape(-1,2,5)
        # Impossible transitions for the known initial binary decision.
        d=d0.bool().reshape(-1,1); allowed=torch.stack([torch.ones_like(d),~d,d,d,~d],dim=2)
        return l.masked_fill(~allowed,-1e4)

def fit_router(data,ths,feature,args,dev):
    x=torch.tensor(data[feature],dtype=torch.float32,device=dev); d=decisions(data['logits'],ths)
    initial=torch.tensor(d[:,0],device=dev); targets=torch.tensor(transition_targets(data['y'],d),device=dev)
    model=RecoveryRouter(x.shape[1]).to(dev); model.mean.copy_(x.mean(0)); model.scale.copy_(x.std(0).clamp_min(.01))
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    for epoch in range(args.router_epochs):
        model.train()
        for ids in torch.randperm(len(x),device=dev).split(128):
            opt.zero_grad(); logits=model(x[ids],initial[ids]); loss=F.cross_entropy(logits.reshape(-1,5),targets[ids].reshape(-1)); loss.backward(); opt.step()
    print(feature,'router target counts:',dict(Counter(targets.cpu().numpy().ravel().tolist())),flush=True)
    return model

def transition_utility(probability, fn_cost):
    return probability @ np.array([0, fn_cost, 1, -fn_cost, -1])

@torch.no_grad()
def utilities(router,data,ths,feature,dev,fn_cost):
    router.eval(); d=decisions(data['logits'],ths); x=torch.tensor(data[feature],device=dev,dtype=torch.float32)
    p=router(x,torch.tensor(d[:,0],device=dev)).softmax(-1).cpu().numpy()
    return transition_utility(p,fn_cost),p

def select_action(u,gate):
    choice=np.argmax(u,axis=1)+1; choice[np.max(u,axis=1)<=gate]=0
    return choice

def route(data,ths,u,gate):
    return choose(data,ths,select_action(u,gate))

def choose(data,ths,choice):
    # Center logits at each action's independently locked calibration threshold.
    # These are decision scores, not calibrated probability estimates.
    score=data['logits'].astype(np.float64)[np.arange(len(choice)),choice]-np.asarray(ths)[choice]
    return score>=0,score,choice

def stats(y,pred,score):
    y=y.astype(bool); pred=pred.astype(bool); tp=int((y&pred).sum()); tn=int((~y&~pred).sum()); fp=int((~y&pred).sum()); fn=int((y&~pred).sum())
    return {'sensitivity':tp/max(1,tp+fn),'specificity':tn/max(1,tn+fp),'accuracy':(tp+tn)/len(y),'auroc':float(roc_auc_score(y,score)),'auprc':float(average_precision_score(y,score)),'TP':tp,'TN':tn,'FP':fp,'FN':fn}

def tune_gate(data,ths,u,args):
    best=None
    for g in [0,.005,.01,.025,.05,.1,.2,.4,.8,1.6,1000000.]:
        pred,s,_=route(data,ths,u,g); r=stats(data['y'],pred,s)
        key=(r['specificity']>=args.specificity, -max(0,args.specificity-r['specificity']),-args.fn_cost*r['FN']-r['FP'],r['specificity'])
        if best is None or key>best[0]: best=(key,g)
    return best[1]

def evaluate(data,ths,u,gate,base_d,base_th,blind_u,blind_gate,fixed_action,sp):
    y=data['y']; n=len(y); primary=decisions(data['logits'],ths)[:,0]
    full=route(data,ths,u,gate); k=int((full[2]!=0).sum())
    # Confidence control: same number of reassessed cases and same alternative heads available;
    # fixed alternative selected on calibration, not the test set.
    confidence_choice=np.zeros(n,dtype=int)
    confidence_choice[np.argsort(np.abs(data['logits'][:,0]-ths[0]),kind='stable')[:k]]=fixed_action
    blind_choice=np.zeros(n,dtype=int)
    ids=np.argsort(-np.max(blind_u,axis=1),kind='stable')[:k]
    blind_choice[ids]=np.argmax(blind_u[ids],axis=1)+1
    outputs={'no_verification_matched_budget':choose(data,ths,blind_choice),'primary':choose(data,ths,np.zeros(n,int)),'evidence_only':choose(data,ths,np.ones(n,int)),'context_only':choose(data,ths,np.full(n,2,int)), 'confidence_review':choose(data,ths,confidence_choice),'recovery_no_verification':route(data,ths,blind_u,blind_gate),'verisight':full}
    base_score=base_d['logits'].astype(np.float64)-base_th; outputs['resnet18']=(base_score>=0,base_score,np.zeros(n,int))
    results={}
    for name,(pred,score,actions) in outputs.items():
        r=stats(y,pred,score); initial=primary; yy=y.astype(bool)
        fpr,tpr,_=roc_curve(y,score); r['retrospective_sensitivity_at_target_specificity']=float(tpr[fpr<=1-sp+1e-12].max())
        r.update({'FN_to_TP':int((~initial&pred&yy).sum()),'FP_to_TN':int((initial&~pred&~yy).sum()),'TP_to_FN':int((initial&~pred&yy).sum()),'TN_to_FP':int((~initial&pred&~yy).sum()),'reassessments':int((actions!=0).sum())})
        r['net_corrected']=r['FN_to_TP']+r['FP_to_TN']-r['TP_to_FN']-r['TN_to_FP']; results[name]=r
    return results,outputs

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,required=True,help='Folder directly containing health/, sick/, tb/')
    ap.add_argument('--manifest',type=Path,default=Path(__file__).with_name('verisight_data_manifest.json')); ap.add_argument('--out',type=Path,default=Path('runs/verisight')); ap.add_argument('--device',default='auto'); ap.add_argument('--size',type=int,default=512); ap.add_argument('--batch',type=int,default=8); ap.add_argument('--workers',type=int,default=0); ap.add_argument('--epochs',type=int,default=15); ap.add_argument('--router-epochs',type=int,default=30); ap.add_argument('--lr',type=float,default=1e-4); ap.add_argument('--pos-weight',type=float,default=3.5); ap.add_argument('--specificity',type=float,default=.90); ap.add_argument('--fn-cost',type=float,default=3.0); ap.add_argument('--seed',type=int,default=42); ap.add_argument('--no-pretrained',action='store_true'); ap.add_argument('--audit-only',action='store_true'); ap.add_argument('--reuse-primary',action='store_true',help='Load existing primary and baseline checkpoints (same training configuration only)'); args=ap.parse_args()
    if args.size<128 or not 0<args.specificity<1: ap.error('size >=128 and specificity in (0,1) required')
    seed_all(args.seed); m=load_manifest(args.manifest); audit(m,args.root)
    if args.audit_only: return
    dev=device_for(args.device); print('Device:',dev,flush=True); args.out.mkdir(parents=True,exist_ok=True)
    dl={s:loader(m[s],args.root,args,train=s=='primary_train') for s in SPLITS}
    model=CEVRNet(not args.no_pretrained and not args.reuse_primary); baseline=Baseline(not args.no_pretrained and not args.reuse_primary)
    if args.reuse_primary:
        for net,name in [(model,'cevr.pt'),(baseline,'baseline.pt')]: net.load_state_dict(torch.load(args.out/name,map_location='cpu',weights_only=True)); net.to(dev)
    else:
        fit_primary(model,dl['primary_train'],dl['calibration'],args,dev,args.out/'cevr.pt'); seed_all(args.seed)
        fit_primary(baseline,dl['primary_train'],dl['calibration'],args,dev,args.out/'baseline.pt',True)
    cal=collect(model,dl['calibration'],dev); rec=collect(model,dl['recovery_train'],dev); bcal=collect(baseline,dl['calibration'],dev,True)
    ths=[threshold(cal['y'],cal['logits'][:,i],args.specificity) for i in range(3)]; bth=threshold(bcal['y'],bcal['logits'],args.specificity)
    r=fit_router(rec,ths,'router_features',args,dev); blind=fit_router(rec,ths,'base',args,dev)
    u,_=utilities(r,cal,ths,'router_features',dev,args.fn_cost); bu,_=utilities(blind,cal,ths,'base',dev,args.fn_cost)
    gate=tune_gate(cal,ths,u,args); bgate=tune_gate(cal,ths,bu,args)
    fixed_action=min([1,2],key=lambda a: args.fn_cost*stats(cal['y'],decisions(cal['logits'],ths)[:,a],cal['logits'][:,a])['FN']+stats(cal['y'],decisions(cal['logits'],ths)[:,a],cal['logits'][:,a])['FP'])
    torch.save(r.state_dict(),args.out/'router.pt'); torch.save(blind.state_dict(),args.out/'router_no_verification.pt')
    config={'thresholds':ths,'baseline_threshold':bth,'gate':gate,'blind_gate':bgate,'fixed_action':fixed_action,'size':args.size,'fn_cost':args.fn_cost,'specificity_target':args.specificity,'actions':ACTIONS,'transitions':TRANSITIONS,'args':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}}
    (args.out/'config.json').write_text(json.dumps(config,indent=2))
    results={}
    for challenge in [None,'border','marker']:
        d=collect(model,dl['test'],dev,challenge=challenge); bd=collect(baseline,dl['test'],dev,True,challenge)
        u,p=utilities(r,d,ths,'router_features',dev,args.fn_cost); bu,_=utilities(blind,d,ths,'base',dev,args.fn_cost)
        report,outputs=evaluate(d,ths,u,gate,bd,bth,bu,bgate,fixed_action,args.specificity); results[challenge or 'original']=report
        if challenge is None:
            import csv
            pred,score,act=outputs['verisight']; initial=decisions(d['logits'],ths)[:,0]
            with (args.out/'test_predictions.csv').open('w',newline='') as f:
                w=csv.writer(f); w.writerow(['image','reference_label','initial_prediction','final_prediction','action','initial_logit','final_decision_score','context_sensitivity','evidence_dependence','control_adjusted_dependence','stability','utility_evidence','utility_context'])
                for i,path in enumerate(d['paths']): w.writerow([path,int(d['y'][i]),int(initial[i]),int(pred[i]),ACTIONS[act[i]],float(d['logits'][i,0]),float(score[i]),*d['signature'][i,:4].tolist(),*u[i].tolist()])
        print('\n'+(challenge or 'original')); print(json.dumps({k:{j:round(v[j],4) for j in ['sensitivity','specificity','auroc','net_corrected','reassessments']} for k,v in report.items()},indent=2),flush=True)
    (args.out/'results.json').write_text(json.dumps(results,indent=2)); print('Saved:',args.out,flush=True)

if __name__=='__main__': main()
