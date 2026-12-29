import csv
import json
import math
from pathlib import Path
import unittest
from prepare import partitions, rectangle
from extract import KEYS, LOSSES

ROOT=Path(__file__).parent


class Review(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.best=json.loads((ROOT/'results/checkpoint.json').read_text())
        with (ROOT/'results/epochs.csv').open() as f:
            cls.rows=list(csv.DictReader(f))

    def test_epochs(self):
        self.assertEqual([int(r["epoch"]) for r in self.rows],list(range(1,26)))
        for r in self.rows:
            self.assertEqual(set(r),set(['epoch',*KEYS,*LOSSES]))
            for k in KEYS:
                self.assertTrue(0<=float(r[k])<=1)
            for k in LOSSES:
                self.assertTrue(math.isfinite(float(r[k])) and float(r[k])>=0)

    def test_checkpoint(self):
        self.assertEqual([self.best[k] for k in KEYS],
                         [.916,.831,.901,.692,.908,.826,.899,.679])
        self.assertEqual(self.best['validation_instances'],213)
        self.assertEqual(float(self.rows[-1]['rectangle_map50_95']), .681)
        self.assertNotEqual(float(self.rows[-1]['box_map50']),self.best['box_map50'])

    def test_split_indices(self):
        ids=range(self.best['training_images']+self.best['validation_images'])
        s=partitions(ids)
        self.assertEqual(s,partitions(ids))
        self.assertEqual([len(s[k]) for k in ['train','val']],[800,200])
        self.assertFalse(set(s['train']) & set(s['val']))

    def test_corner_convention(self):
        # Coordinate limits of the normalized square, independent of any input image.
        bounds=dict(xmin=0,ymin=0,xmax=1,ymax=1,label='polyp')
        self.assertEqual(list(map(float,rectangle(bounds,1,1).split())),
                         [0,0,0,1,0,1,1,0,1])

    def test_reject_invalid_boxes(self):
        for edge in [0,-1,2,math.nan]:
            with self.assertRaises(ValueError):
                rectangle(dict(xmin=0,ymin=0,xmax=edge,ymax=1,label='polyp'),1,1)

    def test_notebook_clean(self):
        nb=json.loads((ROOT/'experiment.ipynb').read_text())
        for c in nb['cells']:
            self.assertFalse(c.get('outputs'))
            self.assertIsNone(c.get('execution_count'))
            if c['cell_type']=='code':
                compile(''.join(c['source']),'cell','exec')
