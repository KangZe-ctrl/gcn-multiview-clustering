import numpy as np
from gcnlab.reliability import agreement_graphs, corrupt_text
from robustness import run, export


def test_gate_bounds_symmetry_and_floor():
    rng=np.random.default_rng(7)
    views=[rng.normal(size=(12,d)) for d in (5,7)]
    raw,gated=agreement_graphs(views,k=3,floor=.2)
    for a,g in zip(raw,gated):
        ad,gd=a.toarray(),g.toarray()
        assert np.allclose(gd,gd.T)
        assert np.all(gd <= ad+1e-7)
        assert np.all(gd >= .2*ad-1e-7)
        assert np.all(gd.diagonal()==0)
    _, identity=agreement_graphs(views,k=3,floor=1)
    assert all(np.allclose(a.toarray(),g.toarray()) for a,g in zip(raw,identity))


def test_corruption_reproducible_and_paired():
    views=[np.eye(8,dtype=np.float32)]*2
    image,text=corrupt_text(views,'swap',.5,42)
    assert np.allclose(image,views[0])
    assert np.count_nonzero(np.any(text!=views[1],axis=1))==4
    assert np.array_equal(text,corrupt_text(views,'swap',.5,42)[1])
    for kind in ('swap','gaussian'):
        assert np.allclose(corrupt_text(views,kind,0,42)[1],views[1])
    assert not np.allclose(corrupt_text(views,'gaussian',.5,42)[1],views[1])
    assert np.allclose(views[1],np.eye(8))


def test_benchmark_and_export(tmp_path):
    rng=np.random.default_rng(1)
    views=[rng.normal(size=(12,d)) for d in (5,7)]
    labels=np.arange(12)%3
    r=run(views,labels,3,neighbors=3,epochs=2,seeds=[42],
          levels=[0,.5],kinds=['swap'])
    assert len(r['trials'])==2
    for s in r['summary']:
        assert len(s['methods'])==7
        delta=s['paired_comparisons']['raw_concat']['acc']
        assert delta['wins']+delta['ties']+delta['losses']==1
    export(r,tmp_path)
    assert (tmp_path/'report.json').is_file()
    assert (tmp_path/'summary.csv').is_file()
    assert (tmp_path/'swap_acc.png').is_file()
