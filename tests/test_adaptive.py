import numpy as np
import torch
from gcnlab.adaptive import fit_adaptive, mask_weights, view_info
from adaptive_benchmark import corrupt, run, export
from cluster import cluster
import pytest


def test_missing_weight_and_graph():
    x=np.eye(6,dtype=np.float32); x[0]=0
    _,a,_,p=view_info(x,2)
    assert not p[0] and a[0].nnz==0 and a[:,0].nnz==0
    w=mask_weights(torch.zeros(3,2),torch.tensor([[True,False],[False,False],[True,True]]))
    assert torch.allclose(w,torch.tensor([[1.,0.],[0.,0.],[.5,.5]]))


def test_fit_and_cluster():
    rng=np.random.default_rng(1)
    views=[rng.normal(size=(12,d)).astype(np.float32) for d in (5,7)]
    views[1][0]=0
    f,h=fit_adaptive(views,k=3,epochs=2,device='cpu')
    assert np.isfinite(f['adaptive_gcn']).all() and len(h)==2
    assert np.allclose(f['weights'].sum(1),1) and f['weights'][0,1]==0
    pred,_,_,_=cluster(views,3,3,2,device='cpu')
    assert pred.shape==(12,)
    views[0][0]=0
    with pytest.raises(ValueError): cluster(views,3,3,2,device='cpu')


def test_matched_corruption_and_report(tmp_path):
    x=np.eye(12,dtype=np.float32)
    a,b=corrupt([x,x],'image','swap',.5,42)
    assert np.array_equal(b,x) and np.count_nonzero(np.any(a!=x,axis=1))==6
    a,b=corrupt([x,x],'text','missing',.5,42)
    assert np.count_nonzero(np.linalg.norm(b,axis=1)==0)==6
    r=run([x,x],np.arange(12)%3,3,3,2,[42],['text'],['missing'],[0,.5],'cpu')
    assert len(r['trials'])==2 and len(r['summary'][0]['methods'])==9
    export(r,tmp_path)
    assert (tmp_path/'index.html').exists() and (tmp_path/'text_missing.png').exists()


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA runner unavailable')
def test_cuda():
    x=np.eye(8,dtype=np.float32)
    f,h=fit_adaptive([x,x],k=2,epochs=2,device='cuda')
    assert np.isfinite(f['adaptive_gcn']).all()
