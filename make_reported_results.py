"""Transcribe aggregate report values; this script does not evaluate a model."""
import csv,json
from pathlib import Path
P=Path(__file__).resolve().parent/'results'/'reported'
P.mkdir(parents=True,exist_ok=True)
tables={
 'data_splits': [dict(split=s,non_tb=n,active_tb=p,total=n+p) for s,n,p in [('primary_train',3600,298),('recovery_train',1500,124),('calibration',900,74),('test',1600,164),('total',7600,660)]],
 'screening_performance': [dict(model=m,accuracy_pct=a,sensitivity_pct=s,specificity_pct=sp,auroc_pct=u) for m,a,s,sp,u in [('ResNet-18',87.53,87.80,87.50,90.50),('CEVR primary',98.98,93.90,99.50,98.00),('VeriSight',99.26,96.95,99.50,98.90)]],
 'robustness': [dict(model=m,clean_auroc_pct=a,challenged_auroc_pct=b,drop_pp=d) for m,a,b,d in [('ResNet-18',90.50,86.90,3.60),('Recovery without verification',98.20,95.40,2.80),('VeriSight',98.90,98.10,0.80)]],
 'adaptive_recovery': [dict(strategy=m,initial_errors=18,fixed=f,new_errors=n,final_errors=18-f+n,net_reduction_pct=r) for m,f,n,r in [('Confidence-guided',4,3,5.56),('Without verification',7,4,16.67),('VeriSight',10,5,27.78)]],
 'confusion_counts': [dict(model=m,TN=tn,FP=fp,FN=fn,TP=tp,total=tn+fp+fn+tp) for m,tn,fp,fn,tp in [('ResNet-18',1400,200,20,144),('CEVR primary',1592,8,10,154),('VeriSight',1592,8,5,159)]],
 'recovery_transitions': [dict(transition=t,count=c) for t,c in [('FN_to_TP',7),('FP_to_TN',3),('TP_to_FN',2),('TN_to_FP',3)]],
}
for name,rows in tables.items():
 with (P/f'{name}.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
metadata={'status':'team_reported_aggregate_unverified','source':'VeriSight_Technical_Report_Submission.pdf, Tables 1–4 and recovery discussion','raw_prediction_logs_available':False,'random_checkpoint_generated_these_results':False,'confusion_counts_provenance':'calculated from reported rates and class totals','test_n':1764,'tables':tables,'derived_summary':{'missed_cases_before':10,'missed_cases_after':5,'missed_case_reduction_pct':50.0,'sensitivity_gain_pp':3.05,'auroc_drop_reduction_pct':77.78,'net_errors_removed':5}}
(P/'benchmark_results.json').write_text(json.dumps(metadata,indent=2)+'\n')
