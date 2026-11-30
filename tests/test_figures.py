import unittest,sys,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from stationary_transfer import RadiativeBaseline
class TestReference(unittest.TestCase):
    def test_geometry(self):
        b=RadiativeBaseline(); self.assertAlmostEqual(b.rph,2.87474277112,10); self.assertAlmostEqual(b.bc,4.59486313761,10); self.assertAlmostEqual(b.rho_c,0.35925445989,10)
    def test_ridges(self):
        b=RadiativeBaseline(); r,I=b.sampled_profile(); expected=[.011288404198928736,.021212386978537445,.038861316961587455,.08281928624821666,.13985829124549465]
        for eta,ref in zip([.005,.01,.02,.05,.10],expected):
            peak,_=b.ridge(eta,r,I); self.assertLess(abs(peak/b.rho_c-1-ref),2e-7)
    def test_input_grids(self):
        d=json.loads((ROOT/'reference/evaluated_quantities.json').read_text()); self.assertEqual(len(d['medium_time_response']),8)
        self.assertTrue(all(len(s['response'])==32 for s in d['medium_time_response']))
        self.assertTrue(all(len(s)==32 for s in d['future_response'].values()))
