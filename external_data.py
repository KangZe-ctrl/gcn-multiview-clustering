"""Optional second real dataset: Flickr30k natural image/caption pairs.

No class labels are supplied by this adapter. Semantic ACC/NMI/ARI cannot be
computed; internal clustering scores are exploratory only.
"""
import argparse
import json
from pathlib import Path
from PIL import Image
from multimodal import extract, PretrainedFeatures


def flickr_rows(n=150,seed=42,revision=None):
    from datasets import load_dataset
    ds=load_dataset('nlphuji/flickr30k',split='test',streaming=True,revision=revision)
    ds=ds.shuffle(seed=seed,buffer_size=64)
    rows=[]; seen=set()
    for i,r in enumerate(ds):
        if not {'image','caption'}.issubset(r):
            raise ValueError('Flickr30k schema changed; expected image and caption.')
        captions=r['caption']
        text=captions[0] if isinstance(captions,(list,tuple)) and captions else captions
        if not isinstance(text,str) or not text.strip(): continue
        sid=str(r.get('img_id',r.get('filename',i)))
        if sid in seen: continue
        if not isinstance(r['image'],Image.Image): raise ValueError('Expected decoded image.')
        rows.append((sid,r['image'].convert('RGB'),text,''))
        seen.add(sid)
        if len(rows)==n: return rows
    raise RuntimeError('Not enough usable image-caption pairs.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--samples',type=int,default=150)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--revision')
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    p.add_argument('--out',type=Path,default=Path('outputs/flickr.npz'))
    a=p.parse_args()
    if a.samples<3: p.error('Need at least three samples.')
    rows=flickr_rows(a.samples,a.seed,a.revision)
    extract(rows,PretrainedFeatures('both',a.device),8,a.out)
    a.out.with_suffix('.metadata.json').write_text(json.dumps({'dataset':'nlphuji/flickr30k',
        'split':'test','sampling_seed':a.seed,'revision':a.revision,'n_samples':a.samples,
        'labels':False,'caption_selection':'first caption'},indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
