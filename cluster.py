"""Use the adaptive GCN on a new batch of paired feature vectors."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from gcnlab.adaptive import fit_adaptive
from gcnlab.evaluation import evaluate


def cluster(views,k,neighbors=10,epochs=100,seed=42,device='auto',labels=None):
    if not 2<=k<len(views[0]): raise ValueError('Require 2 <= clusters < n.')
    if any(np.any(np.linalg.norm(v,axis=1)==0) for v in views):
        if np.any((np.linalg.norm(views[0],axis=1)==0)&(np.linalg.norm(views[1],axis=1)==0)):
            raise ValueError('A sample with both views missing cannot be assigned meaningfully.')
    features,history=fit_adaptive(views,neighbors,epochs,seed,device)
    pred,scores=evaluate(features['adaptive_gcn'],k,seed,labels)
    return pred,scores,features,history


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--clusters',type=int,required=True)
    p.add_argument('--neighbors',type=int,default=10)
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    p.add_argument('--out',type=Path,default=Path('outputs/clusters'))
    a=p.parse_args()
    with np.load(a.data,allow_pickle=False) as f:
        views=[f['x1'],f['x2']]; ids=f['ids'] if 'ids' in f else np.arange(len(views[0]))
        labels=f['y'] if 'y' in f else None
    pred,scores,features,history=cluster(views,a.clusters,a.neighbors,a.epochs,a.seed,a.device,labels)
    a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/'assignments.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['id','cluster','view1_weight','view2_weight'])
        w.writerows(zip(ids,pred,*features['weights'].T))
    np.savez_compressed(a.out/'embedding.npz',ids=ids,embedding=features['adaptive_gcn'],clusters=pred,weights=features['weights'])
    (a.out/'metrics.json').write_text(json.dumps({'scores':scores,'loss':history},indent=2),encoding='utf-8')
    print(json.dumps(scores))


if __name__=='__main__':
    main()
