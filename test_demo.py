import json, math
from pathlib import Path
from demo_model import DemoModel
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
b=json.loads((ROOT/'results/reported/benchmark_results.json').read_text())
for cm,metrics in zip(b['tables']['confusion_counts'],b['tables']['screening_performance']):
    tn,fp,fn,tp=(cm[k] for k in ('TN','FP','FN','TP'))
    assert cm['total']==1764 and tp+fn==164 and tn+fp==1600
    for actual,key in [(100*(tp+tn)/1764,'accuracy_pct'),(100*tp/(tp+fn),'sensitivity_pct'),(100*tn/(tn+fp),'specificity_pct')]: assert abs(actual-metrics[key])<0.006
for row in b['tables']['adaptive_recovery']:
    assert abs(100*(row['fixed']-row['new_errors'])/row['initial_errors']-row['net_reduction_pct'])<.006
print('PASS: 2 live synthetic forward passes; dimensions, router probabilities, and reported-table arithmetic. No benchmark model evaluation performed.')
