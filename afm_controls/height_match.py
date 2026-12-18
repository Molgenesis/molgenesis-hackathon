"""Create equal ring-height comparisons from clean simulated scans, without reading any real sites.

Run from afm_controls. Uses the standard train/val/test arrays and held-out toat_probe.
The paired views are deliberately derived on demand, so the repository stores each field once.
"""
import csv
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'ring_heights'
DATA = ROOT / 'dataset'
SPLITS = ('train', 'val', 'test', 'toat_probe')
ARMS = ('H', 'CH3', 'OH', 'NH2', 'CHO', 'COOH', 'OCH3', 'F', 'Cl', 'Br')
NOMINAL = np.array([6.8, 7.0, 7.2])


def table(tag):
    with (DATA / f'{tag}.csv').open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def offset(row):
    # The envelope is at z=0. Subtract the ring mean from the physical tip coordinate.
    return float(row['neighbor_z_vs_ring_mean_A']) - float(row['neighbor_z_A'])


def interpolate(stack, source, requested):
    if not np.all(np.isfinite(requested)) or not np.all(np.diff(source)>0) or len(source)<2:
        raise ValueError('Expected finite heights and an increasing source grid')
    if requested.min() < source.min() - 1e-8 or requested.max() > source.max() + 1e-8:
        raise ValueError('Refusing to extrapolate')
    j = np.clip(np.searchsorted(source, requested), 1, len(source) - 1)
    f = ((requested - source[j-1]) / (source[j] - source[j-1]))[:, None, None]
    return (stack[j-1] * (1-f) + stack[j] * f).astype('f4')


def coordinate(r):
    return .18 * (np.array([float(r['row_px']), float(r['column_px'])]) -
                  (float(r['frame_pixels']) - 1) / 2)


def build(tag):
    rows = table(tag)
    with np.load(DATA / f'{tag}.npz', allow_pickle=False) as data:
        if data['sample_id'].tolist() != [r['sample_id'] for r in rows]:
            raise ValueError(tag)
        clean = data['clean_hz']
        z = data['z_A']
    groups = defaultdict(lambda: defaultdict(dict))
    for idx, r in enumerate(rows):
        arm = r['stack'].split('_', 1)[1]
        if arm in ARMS:
            groups[r['panel'], r['tip']][arm][int(r['site_index'])] = idx
    out = []
    arrays = defaultdict(list)
    noise = np.loadtxt(ROOT / 'noise_profile.csv', delimiter=',', skiprows=1)
    for (panel, tip), mapping in sorted(groups.items()):
        if set(mapping) != set(ARMS):
            raise ValueError(panel)
        ids = set.intersection(*(set(m) for m in mapping.values()))
        ref = mapping['H']
        site = next(i for i in ids if rows[ref[i]]['role'] == 'target')
        # A second, fixed bare-H location tests if the model can infer the label remotely.
        dist = lambda j: np.linalg.norm(coordinate(rows[ref[j]]) - coordinate(rows[ref[site]]))
        back = max((i for i in sorted(ids) if i != site and rows[ref[i]]['label'] == 'H'), key=dist)
        starts = np.array([offset(rows[mapping[a][site]]) for a in ARMS])
        ring_z = NOMINAL + starts.max() + .05
        # Identical blur and roughness scale in the two height treatments. Independent random
        # realizations for each molecule, shared between treatments for a paired comparison.
        seed = int(hashlib.sha256(f'panel-{panel}-{tip}'.encode()).hexdigest()[:12], 16)
        rng = np.random.default_rng(seed)
        prof = noise[rng.integers(len(noise))]
        sigma = rng.uniform(.42, .85)
        scales = np.stack([np.ptp(np.percentile(clean[mapping[a][site], [0,2,4]], [.5,99.5], axis=(1,2)), axis=0)
                           for a in ARMS])
        scale = np.maximum(.3, np.median(scales, axis=0))[:, None, None]
        for arm, start in zip(ARMS, starts):
            id_target = mapping[arm][site]
            id_back = mapping[arm][back]
            r = rows[id_target]
            b = rows[id_back]
            assert r['role'] == 'target' and b['label'] == 'H'
            assert np.allclose(coordinate(r), coordinate(rows[ref[site]]))
            assert np.allclose(coordinate(b), coordinate(rows[ref[back]]))
            assert np.isclose(start, offset(b))
            assert (r['element'] if r['label'] == 'halogen' else r['label']) == arm
            wanted = ring_z - start
            out.append(dict(sample_id=r['sample_id'],background_id=b['sample_id'],core=r['core'],
                            split=tag,panel=panel,tip=tip,arm=arm,label=r['label'],background_distance_A=dist(back),
                            z_offset_A=start,blur_px=sigma,noise_profile=int(prof[0])))
            arrays['ring_z_A'].append(ring_z)
            arrays['source_z_A'].append(wanted)
            for i, area in [(id_target, 'target'), (id_back, 'background')]:
                base = clean[i, [0,2,4]]
                matched = interpolate(clean[i], z, wanted)
                x, y = prof[4:6]
                dev = scale * (x * rng.standard_normal(base.shape) +
                               np.sqrt(max(y*y-x*x, 0)) * rng.standard_normal((3,28,1)))
                for name, a in [('envelope',base), ('ring',matched)]:
                    k = f'{area}_{name}'
                    arrays[k + '_clean_hz'].append(a)
                    arrays[k + '_hz'].append((gaussian_filter(a,(0,sigma,sigma)) + dev).astype('f4'))
                # A coarser-grid midpoint error check. This estimates sensitivity, not a bound.
                coarse = (clean[i,:-2:2] + clean[i,2::2]) * .5
                truth = clean[i,1:-1:2]
                ratio = np.sqrt(np.mean((truth - coarse)**2)) / (np.std(truth)+1e-7)
                out[-1][area+'_coarse_rms_over_sd'] = float(ratio)
    OUT.mkdir(exist_ok=True)
    with (OUT / f'{tag}.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=out[0])
        w.writeheader()
        w.writerows(out)
    np.savez(OUT / f'{tag}.npz',sample_id=np.array([r['sample_id'] for r in out]),
             envelope_z_A=NOMINAL,pitch_A=.18,**{k:np.stack(a) for k,a in arrays.items()})
    return check(tag)


def check(tag):
    with (OUT / f'{tag}.csv').open() as f:
        rows = list(csv.DictReader(f))
    with np.load(OUT / f'{tag}.npz', allow_pickle=False) as a:
        assert a['sample_id'].tolist() == [r['sample_id'] for r in rows]
        assert len(rows) == len(set(a['sample_id'])) and len(rows) % len(ARMS) == 0
        assert np.allclose(a['ring_z_A'], a['source_z_A'] + np.array([float(r['z_offset_A']) for r in rows])[:,None])
        assert a['source_z_A'].min() >= 6.8 and a['source_z_A'].max() <= 8.3
        assert np.max(np.ptp(a['ring_z_A'].reshape(-1,len(ARMS),3),axis=1)) < 1e-8
        for k in a.files:
            if k.endswith('_hz'):
                v = a[k]
                assert v.shape == (len(rows),3,28,28) and np.isfinite(v).all() and v.dtype==np.float32
        for i in range(0,len(rows),len(ARMS)):
            subset=rows[i:i+len(ARMS)]
            assert tuple(r['arm'] for r in subset)==ARMS
            assert len({(r['panel'],r['tip'],r['core']) for r in subset})==1
    return dict(n=len(rows),panels=len(set(r['panel'] for r in rows)),
                cores=len(set(r['core'] for r in rows)),
                distant=sum(float(r['background_distance_A'])>=4.5 for r in rows),
                median_coarse_relative_rms=float(np.median([float(r['target_coarse_rms_over_sd']) for r in rows])))


if __name__ == '__main__':
    counts={tag:build(tag) for tag in SPLITS}
    print(json.dumps(counts,indent=2))
    (OUT / 'counts.json').write_text(json.dumps(counts,indent=2))
