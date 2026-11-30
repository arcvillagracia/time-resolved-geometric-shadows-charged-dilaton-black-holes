import sys
from pathlib import Path
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from paper_equations import Geometry,HARMONICS,RadiativeProfile,alpha1_from_harmonics,shape_norm  # noqa:E402

class TestP3BReference(unittest.TestCase):
    def test_geometry(self):
        g=Geometry()
        self.assertAlmostEqual(g.rph,2.87474277112,places=10)
        self.assertAlmostEqual(g.bc,4.59486313761,places=10)
        self.assertAlmostEqual(g.alpha0,0.36746889731,places=10)
        self.assertAlmostEqual(g.rho_c,0.35925445989,places=10)
        self.assertAlmostEqual(g.kappa,0.43232208823,places=9)
        self.assertAlmostEqual(g.Clog,0.02986516404,places=9)

    def test_eq58(self):
        z=np.linspace(0,2*np.pi,20001)
        a1=alpha1_from_harmonics(z,2.58e-6,-8.98318e-4,5.63734e-4)
        self.assertLess(abs(a1[0]),1e-15)
        self.assertLess(abs(a1[-1]),1e-15)

    def test_shape_norm(self):
        _,A2,A3=HARMONICS[20.0]
        self.assertAlmostEqual(shape_norm(A2,A3),2.42300e-3,places=8)
        _,A2,A3=HARMONICS[150.0]
        self.assertLess(abs(shape_norm(A2,A3)-1.07349e-8)/1.07349e-8,3e-3)

    def test_direct_profile_finite(self):
        g=Geometry(); rp=RadiativeProfile(g,order=128)
        vals=rp.intensity_rho(np.array([0.8*g.rho_c,0.95*g.rho_c,1.05*g.rho_c]))
        self.assertTrue(np.all(np.isfinite(vals)))
        self.assertTrue(np.all(vals>0))

if __name__=="__main__":
    unittest.main()
