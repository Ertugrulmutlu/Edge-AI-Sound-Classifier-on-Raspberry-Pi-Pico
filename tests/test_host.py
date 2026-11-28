"""Host-side regression tests; no microphone or Pico connection is needed."""
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from Python_side.dataset_tool import feature_extraction as offline
from Python_side.simulation_tool import simulation as live
from Python_side.model_train import train_ml

ROOT = Path(__file__).resolve().parents[1]


class FeatureTests(unittest.TestCase):
    def test_feature_dimension_and_finite_values(self):
        t = np.arange(1600, dtype=np.float32) / 16000
        signal = (0.25 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
        vector = live.extract_features_live(signal, 16000)
        self.assertEqual(vector.shape, (33,))
        self.assertTrue(np.isfinite(vector).all())

    def test_offline_live_agreement(self):
        rng = np.random.default_rng(42)
        signal = rng.normal(0, 0.2, 1600).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'source__example.wav'
            sf.write(path, signal, 16000, subtype='FLOAT')
            recorded = offline.per_snippet_features(str(path))
        streamed = live.extract_features_live(signal, 16000)
        np.testing.assert_allclose(recorded, streamed, rtol=2e-3, atol=2e-4)

    def test_source_id(self):
        self.assertEqual(offline.extract_source_from_filename('recording_a__abc.wav'), 'recording_a')


class TrainingTests(unittest.TestCase):
    def test_group_split_separates_sources(self):
        labels = ['baby', 'doorbell', 'other', 'smoke_alarm']
        y = np.repeat(np.arange(4), 4)
        sources = np.array([f'{label}_{source}' for label in labels for source in (0, 0, 1, 1)])
        ok, counts = train_ml.can_do_group_split(y, sources, labels)
        self.assertTrue(ok)
        self.assertEqual(set(counts.values()), {2})
        tr, te = train_ml.group_split_indices(y, sources, labels)
        self.assertFalse(set(tr) & set(te))
        self.assertFalse(set(sources[tr]) & set(sources[te]))
        self.assertEqual(set(y[tr]), set(range(4)))
        self.assertEqual(set(y[te]), set(range(4)))
        self.assertEqual(len(tr) + len(te), len(y))

    def test_normalization(self):
        x = np.array([[1., 2.], [3., 2.], [5., 2.]])
        mu, sigma = train_ml.zfit(x)
        normalized = train_ml.zapply(x, mu, sigma)
        np.testing.assert_allclose(normalized.mean(axis=0), [0., 0.], atol=1e-7)
        self.assertTrue(np.isfinite(normalized).all())


class ModelHeaderTests(unittest.TestCase):
    def test_model_contract(self):
        header = (ROOT / 'cpp_side/model_params.hpp').read_text(encoding='utf-8')
        self.assertRegex(header, r'CLASSES\s*=\s*4\s*;')
        self.assertRegex(header, r'FEATS\s*=\s*33\s*;')
        labels = re.search(r'LABELS\[CLASSES\]\s*=\s*\{([^}]+)\}', header).group(1)
        self.assertEqual(re.findall(r'"([^"]+)"', labels), ['baby', 'doorbell', 'other', 'smoke_alarm'])
        for name in ('MU', 'SIGMA'):
            values = re.search(rf'{name}\[FEATS\]\s*=\s*\{{([^}}]+)\}}', header).group(1)
            arr = np.array([float(v.strip().rstrip('f')) for v in values.split(',')])
            self.assertEqual(arr.shape, (33,))
            self.assertTrue(np.isfinite(arr).all())
            if name == 'SIGMA':
                self.assertTrue((arr > 0).all())
        weights = re.search(r'W\[CLASSES\]\[FEATS\+1\]\s*=\s*\{(.*?)\};', header, re.S).group(1)
        rows = re.findall(r'\{([^}]+)\}', weights)
        matrix = np.array([[float(v.strip().rstrip('f')) for v in row.split(',')] for row in rows])
        self.assertEqual(matrix.shape, (4, 34))
        self.assertTrue(np.isfinite(matrix).all())


if __name__ == '__main__':
    unittest.main()
