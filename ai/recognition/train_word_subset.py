"""Train balanced top-N or next-N vocabulary models from cached video features."""
from __future__ import annotations
import argparse, csv, json
from collections import Counter
from pathlib import Path
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
ROOT=Path(__file__).resolve().parents[2]
FEATURES=ROOT/'datasets/processed/isl_words/word_features.npz'
OUT=ROOT/'datasets/processed/isl_words'
SEED=20261222

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--offset',type=int,default=0); parser.add_argument('--classes',type=int,default=30); parser.add_argument('--name',default='common30')
    args=parser.parse_args()
    data=np.load(FEATURES,allow_pickle=False); X=np.asarray(data['X'],dtype=np.float32); y=np.asarray(data['y']).astype(str)
    counts=Counter(y.tolist()); selected=[lab for lab,_ in counts.most_common()[args.offset:args.offset+args.classes]]
    if len(selected)<args.classes: raise SystemExit(f'Only {len(selected)} labels available')
    per_class=min(counts[lab] for lab in selected); rng=np.random.default_rng(SEED+args.offset); keep=[]
    for lab in selected:
        ids=np.flatnonzero(y==lab); keep.extend(rng.choice(ids,size=per_class,replace=False).tolist())
    keep=np.asarray(keep); X,y=X[keep],y[keep]
    xtr,xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=SEED,stratify=y)
    model=make_pipeline(StandardScaler(),SVC(C=4.0,kernel='rbf',class_weight='balanced'))
    model.fit(xtr,ytr); pred=model.predict(xte); labels=sorted(set(y))
    report=classification_report(yte,pred,labels=labels,output_dict=True,zero_division=0)
    metrics={'dataset_sources':['INCLUDE','Amrita SLR','Emergency cropped'],'classes':len(labels),'labels':labels,'balanced_clips_per_class':per_class,'clips_total':len(y),'train_clips':len(ytr),'test_clips':len(yte),'test_accuracy':float(accuracy_score(yte,pred)),'test_macro_f1':float(f1_score(yte,pred,labels=labels,average='macro',zero_division=0)),'split_note':'Random clip split; signer-independent performance is not established.'}
    joblib.dump({'model':model,'labels':labels,'frames':12,'feature_count':128,'vocabulary':args.name},OUT/f'isl_word_svm_{args.name}.joblib')
    (OUT/f'{args.name}_metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
    (OUT/f'{args.name}_per_word_metrics.json').write_text(json.dumps({k:v for k,v in report.items() if isinstance(v,dict)},indent=2)+'\n')
    mat=confusion_matrix(yte,pred,labels=labels)
    with (OUT/f'{args.name}_confusion.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['actual\\predicted',*labels])
        for label,row in zip(labels,mat): w.writerow([label,*map(int,row)])
    print(json.dumps(metrics,indent=2))
if __name__=='__main__': main()
