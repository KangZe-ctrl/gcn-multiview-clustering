"""Extract paired image/text embeddings and optionally cluster them end to end."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from sklearn.preprocessing import normalize as l2

CLIP_ID = 'openai/clip-vit-base-patch32'
BERT_ID = 'google-bert/bert-base-uncased'
FASHION_ID = 'ashraq/fashion-product-images-small'
CATEGORIES = ('Tshirts', 'Casual Shoes', 'Watches', 'Handbags', 'Sunglasses')
FINE_CATEGORIES = ('Tshirts', 'Shirts', 'Tops', 'Kurtas', 'Sweatshirts')


def read_manifest(path):
    path = Path(path)
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not {'image', 'text'}.issubset(reader.fieldnames or []):
            raise ValueError('CSV requires image and text columns; id and label are optional.')
        rows = []
        for i, row in enumerate(reader):
            image = (row.get('image') or '').strip()
            caption = (row.get('text') or '').strip()
            if not image or not caption:
                raise ValueError(f'Missing image/text in row {i+2}')
            imgpath = (path.parent / image).resolve()
            if not imgpath.is_file():
                raise FileNotFoundError(imgpath)
            rows.append((row.get('id') or str(i), imgpath, caption, (row.get('label') or '').strip()))
    return validate_rows(rows)


def validate_rows(rows):
    if len(rows) < 3 or len({str(r[0]) for r in rows}) != len(rows):
        raise ValueError('Need at least three pairs and unique sample IDs.')
    if any(not str(r[2]).strip() for r in rows):
        raise ValueError('Every pair requires nonempty text.')
    if any(r[3] for r in rows) and not all(r[3] for r in rows):
        raise ValueError('Labels must be present for every row or absent for every row.')
    return rows


def fashion_rows(per_class=30, seed=42, dataset_id=FASHION_ID, revision=None, categories=CATEGORIES):
    from datasets import load_dataset
    if per_class < 1:
        raise ValueError('per_class must be positive')
    ds = load_dataset(dataset_id, split='train', streaming=True, revision=revision)
    ds = ds.shuffle(seed=seed, buffer_size=256)
    counts = dict.fromkeys(categories, 0)
    rows = []
    seen = set()
    for i, r in enumerate(ds):
        if not {'articleType', 'productDisplayName', 'image'}.issubset(r):
            raise ValueError('Dataset schema changed: expected articleType, productDisplayName, image.')
        category = r['articleType']
        caption = str(r['productDisplayName'] or '').strip()
        sid = str(r.get('id', i))
        if category not in counts or counts[category] >= per_class or not caption or sid in seen:
            continue
        if not isinstance(r['image'], Image.Image):
            raise ValueError('Expected decoded PIL image from dataset.')
        rows.append((sid, r['image'].convert('RGB'), caption, category))
        counts[category] += 1
        seen.add(sid)
        if min(counts.values()) == per_class:
            break
    if min(counts.values()) != per_class:
        raise RuntimeError(f'Not enough examples for the requested categories: {counts}')
    return validate_rows(rows)


def rgb(source):
    if isinstance(source, Image.Image):
        return source.convert('RGB')
    with Image.open(source) as im:
        return im.convert('RGB')


class PretrainedFeatures:
    def __init__(self, text_mode='both', device='auto', offline=False):
        from transformers import CLIPModel, CLIPProcessor, AutoTokenizer, AutoModel
        self.device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if device == 'auto' else device)
        self.mode = text_mode
        kw = {'local_files_only': offline}
        self.clip = CLIPModel.from_pretrained(CLIP_ID, **kw).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(CLIP_ID, **kw)
        if text_mode in ('bert', 'both'):
            self.tokenizer = AutoTokenizer.from_pretrained(BERT_ID, **kw)
            self.bert = AutoModel.from_pretrained(BERT_ID, **kw).to(self.device).eval()

    @torch.inference_mode()
    def __call__(self, images, texts):
        image_inputs = self.processor(images=images, return_tensors='pt').to(self.device)
        visual = self.clip.get_image_features(**image_inputs).cpu().numpy()
        parts = []
        if self.mode in ('clip', 'both'):
            ti = self.processor(text=texts, padding=True, truncation=True, max_length=77, return_tensors='pt').to(self.device)
            parts.append(l2(self.clip.get_text_features(**ti).cpu().numpy()))
        if self.mode in ('bert', 'both'):
            bi = self.tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors='pt').to(self.device)
            hidden = self.bert(**bi).last_hidden_state
            mask = bi['attention_mask'].unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
            parts.append(l2(pooled.cpu().numpy()))
        return l2(visual), l2(np.concatenate(parts, axis=1))


def extract(rows, encoder, batch_size, out):
    validate_rows(rows)
    if batch_size < 1:
        raise ValueError('Batch size must be positive')
    xs, ts = [], []
    for i in range(0, len(rows), batch_size):
        batch = rows[i:i+batch_size]
        x, t = encoder([rgb(r[1]) for r in batch], [r[2] for r in batch])
        for z in (x, t):
            if z.ndim != 2 or len(z) != len(batch) or not z.shape[1] or not np.isfinite(z).all():
                raise ValueError('Encoder returned invalid features.')
        xs.append(x)
        ts.append(t)
    payload = {'x1': np.concatenate(xs).astype(np.float32), 'x2': np.concatenate(ts).astype(np.float32),
               'ids': np.asarray([str(r[0]) for r in rows], dtype=str)}
    if all(r[3] for r in rows):
        payload['y'] = np.asarray([r[3] for r in rows], dtype=str)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('wb') as f:
        np.savez_compressed(f, **payload)
    return payload


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--manifest', type=Path)
    group.add_argument('--fashion', action='store_true')
    p.add_argument('--dataset-id', default=FASHION_ID)
    p.add_argument('--dataset-revision')
    p.add_argument('--subset', choices=['original','fine-grained'], default='original')
    p.add_argument('--extract-only', action='store_true')
    p.add_argument('--per-class', type=int, default=30)
    p.add_argument('--text-mode', choices=['clip', 'bert', 'both'], default='both')
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--offline', action='store_true', help='Only use cached model files; manifest mode only')
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--out', type=Path, default=Path('outputs/paired.npz'))
    p.add_argument('--clusters', type=int, help='Run clustering as well when specified; fashion defaults to 5')
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--neighbors', type=int, default=10)
    a = p.parse_args()
    if a.fashion and a.offline:
        p.error('Fashion dataset requires online access; use a local manifest in offline mode.')
    categories = CATEGORIES if a.subset == 'original' else FINE_CATEGORIES
    rows = fashion_rows(a.per_class, a.seed, a.dataset_id, a.dataset_revision, categories) if a.fashion else read_manifest(a.manifest)
    data = extract(rows, PretrainedFeatures(a.text_mode, a.device, a.offline), a.batch_size, a.out)
    meta = {'source': a.dataset_id if a.fashion else 'local_manifest', 'dataset_revision': a.dataset_revision,
            'sampling_seed': a.seed, 'categories': list(categories) if a.fashion else None,
            'per_class': a.per_class if a.fashion else None, 'clip': CLIP_ID,
            'bert': BERT_ID if a.text_mode != 'clip' else None, 'text_mode': a.text_mode,
            'shapes': [list(data[k].shape) for k in ('x1', 'x2')]}
    a.out.with_suffix('.metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    clusters = a.clusters if a.clusters is not None else (len(categories) if a.fashion else None)
    if clusters is not None and not a.extract_only:
        from benchmark import run
        report, preds = run([data['x1'], data['x2']], data.get('y'), clusters, [42,43,44], a.neighbors, a.epochs)
        report['source'] = meta
        target = a.out.with_suffix('.report.json')
        target.write_text(json.dumps(report, indent=2), encoding='utf-8')
        with a.out.with_suffix('.clusters.csv').open('w', encoding='utf-8', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['id', *preds])
            writer.writerows(zip(data['ids'], *preds.values()))
        print(json.dumps(report['summary'], indent=2))
    print('Saved paired features:', a.out)


if __name__ == '__main__':
    main()
