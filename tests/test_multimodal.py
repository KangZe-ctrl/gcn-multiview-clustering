import csv
import numpy as np
from PIL import Image
import pytest
from multimodal import read_manifest, extract
from benchmark import run


def test_manifest_and_extraction(tmp_path):
    manifest = tmp_path / 'data.csv'
    with manifest.open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['id', 'image', 'text', 'label'])
        for i in range(6):
            Image.new('RGB', (8, 8), (i * 40, 20, 30)).save(tmp_path / f'{i}.png')
            w.writerow([f's{i}', f'{i}.png', f'item {i}', str(i % 2)])
    def fake_encoder(images, texts):
        return np.asarray([np.asarray(im).mean(axis=(0,1)) for im in images]), np.asarray([[len(t), int(t[-1])] for t in texts])
    rows = read_manifest(manifest)
    out = tmp_path / 'features.npz'
    data = extract(rows, fake_encoder, 2, out)
    assert data['x1'].shape == (6, 3) and data['x2'].shape == (6, 2)
    with np.load(out, allow_pickle=False) as f:
        assert f['ids'].tolist() == [f's{i}' for i in range(6)]
        assert f['y'].tolist() == [str(i % 2) for i in range(6)]
    report, preds = run([data['x1'], data['x2']], data['y'], 2, [42], 2, 2)
    assert len(preds['residual_gcn']) == 6 and 'acc' in report['delta_vs_raw_concat']


def test_missing_file(tmp_path):
    p = tmp_path / 'bad.csv'
    p.write_text('image,text\nmissing.png,caption\n', encoding='utf-8')
    with pytest.raises(FileNotFoundError):
        read_manifest(p)


def test_label_free_benchmark():
    rng = np.random.default_rng(4)
    views = [rng.normal(size=(12, d)) for d in (5, 8)]
    report, preds = run(views, None, 3, [42], 3, 2)
    assert not report['delta_vs_raw_concat']
    assert 'silhouette' in report['summary']['raw_concat']
    assert len(preds['residual_gcn']) == 12
