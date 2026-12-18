"""Fast safeguards for analysis code. Run from afm_controls with python -m unittest test_controls."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import csv
import json
import numpy as np

from height_match import ARMS, DATA, NOMINAL, SPLITS, coordinate, interpolate, offset, table
import load_sites
from window_transfer import select,train_starts


class HeightTests(unittest.TestCase):
    def test_interpolation_preserves_constant_and_linear_field(self):
        z = np.arange(16) * .1 + 6.8
        pixels = np.arange(9).reshape(1,3,3)
        field = z[:,None,None] * pixels - 4.
        wanted = np.array([6.8, 6.848, 7.044, 8.3])
        actual = interpolate(field, z, wanted)
        np.testing.assert_allclose(actual, wanted[:,None,None]*pixels-4., atol=3e-6)
        self.assertEqual(actual.dtype, np.float32)

    def test_interpolation_forbids_extrapolation(self):
        z = np.array([6.8, 6.9])
        for bad in ([6.6], [7.0], [np.nan]):
            with self.assertRaises(ValueError):
                interpolate(np.zeros((2,2,2)),z,np.array(bad))

    def test_coordinate_origin_moves_when_the_field_expands(self):
        first = dict(frame_pixels=128, row_px=34., column_px=56.)
        other = dict(frame_pixels=144, row_px=42., column_px=64.)
        np.testing.assert_allclose(coordinate(first),coordinate(other))

    def test_ring_plane_offset_sign(self):
        # If the mean ring plane is 0.6 A below the envelope, the tip is 0.6 A farther away.
        r = {'neighbor_z_A':-.4, 'neighbor_z_vs_ring_mean_A':.2}
        self.assertAlmostEqual(offset(r),.6)
        self.assertAlmostEqual(NOMINAL[0] + offset(r),7.4)

    def test_ten_arms_have_one_physical_window_per_panel(self):
        seen = set()
        total = 0
        for split in SPLITS:
            rows = table('focus_'+split)
            buckets = {}
            parents = {r['core'] for r in rows}
            self.assertFalse(seen.intersection(parents))
            seen.update(parents)
            for r in rows:
                arm = r['stack'].split('_',1)[1]
                if r['role']=='target' and arm in ARMS:
                    buckets.setdefault((r['panel'],r['tip']),{})[arm]=offset(r)
            for group in buckets.values():
                self.assertEqual(set(group),set(ARMS))
                z = NOMINAL + max(group.values()) + .05
                self.assertGreaterEqual(z.min()-max(group.values()),6.8)
                self.assertLessEqual(z.max()-min(group.values()),8.3)
                total += len(group)
        self.assertEqual(total,840)


class DataBoundaryTests(unittest.TestCase):
    def test_training_augmentation_is_per_field_and_split_safe(self):
        rows=table('train')+table('train_relief')
        for mode in ('fixed','ring_mix','random_mix'):
            starts=train_starts(rows,mode)
            reverse=train_starts(rows[::-1],mode)
            np.testing.assert_array_equal(starts,reverse[::-1])
            fields={}
            for r,k in zip(rows,starts):
                self.assertEqual(k,fields.setdefault((r['stack'],r['tip']),k))
                self.assertTrue(0<=k<=11)
            self.assertEqual(len(fields),616)
            self.assertTrue(all(min(fields[key,'0'],fields[key,'1'])==0 for key,tip in fields))
            with self.assertRaises(ValueError):
                train_starts(rows + table('val')[:1],mode)

    def test_height_window_boundaries(self):
        x=np.arange(32).reshape(2,16,1,1)
        out=select(x,[0,11])
        np.testing.assert_array_equal(out[:,:,0,0],[[0,2,4],[27,29,31]])
        for invalid in (-1,12,1.5):
            with self.assertRaises(ValueError):
                select(x,invalid)

    def test_loader_refuses_misaligned_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'train.csv').write_text('sample_id,label\na,H\nb,OH\n')
            np.savez(root/'train.npz',sample_id=['b','a'],noisy_hz=np.zeros((2,16,28,28)))
            with patch.object(load_sites,'D',root), self.assertRaisesRegex(ValueError,'ID order mismatch'):
                load_sites.read_tag('train')

    def test_loader_excludes_diagnostics(self):
        for split in ['toat_probe','control','h2pc_sensitivity','stress_test']:
            with self.assertRaises(ValueError):
                load_sites.load(split)

    def test_per_view_results_reproduce_scores(self):
        with (DATA/'two_stage_predictions.csv').open() as f:
            rows=list(csv.DictReader(f))
        scores=json.loads((DATA/'two_stage.json').read_text())
        for split in ('val','test','control','toat_probe'):
            part=[r for r in rows if r['set']==split]
            rec=scores[split]
            self.assertEqual(len(part),rec['samples'])
            self.assertEqual(len({r['sample_id'] for r in part}),len(part))
            truth={r['sample_id']:r['label'] for r in table(split)}
            if split in ('test','val'):
                truth.update({r['sample_id']:r['label'] for r in table(split+'_relief')})
            self.assertEqual({r['sample_id']:r['label'] for r in part},truth)
            self.assertEqual(sum(r['label']=='H' and r['final']!='H' for r in part),rec['false_positives'])
            sub=[r for r in part if r['label']!='H']
            self.assertEqual(len(sub),rec['substituted'])
            self.assertEqual(sum(r['final']=='H' for r in sub),rec['missed'])
            self.assertEqual(sum(r['if_substituted']==r['label'] for r in sub),rec['conditional_correct'])
            self.assertEqual(sum(r['final']==r['label'] for r in sub),rec['end_to_end_correct_on_substitutions'])


if __name__ == '__main__':
    unittest.main()
