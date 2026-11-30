"""Reference equations for the P3B public reproduction package.

Author: Al Rey Villagracia
Affiliation: Department of Physics, De La Salle University, Manila, Philippines 0922
Email: al.villagracia@dlsu.edu.ph
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq
from scipy.special import i0e

PI = np.pi


@dataclass(frozen=True)
class Geometry:
    M: float = 1.0
    q: float = 0.8
    a: float = 1.0
    ro: float = 12.0

    @property
    def Q(self) -> float:
        return self.M * self.q

    @property
    def rp(self) -> float:
        # Eq. (4), specialized to a=1.
        if abs(self.a - 1.0) > 1e-14:
            raise ValueError("The P3B radiative reference model uses a=1.")
        return 2.0 * self.M

    @property
    def rm(self) -> float:
        return self.Q * self.Q / self.M

    def f(self, r):
        r = np.asarray(r, dtype=float)
        return 1.0 - self.rp / r

    def R2(self, r):
        r = np.asarray(r, dtype=float)
        return r * (r - self.rm)

    def Vnull(self, r):
        r = np.asarray(r, dtype=float)
        return (r - self.rp) / (r * r * (r - self.rm))

    @property
    def rph(self) -> float:
        # Eq. (B1), identical to the exterior root of Eq. (6) at a=1.
        M, Q = self.M, self.Q
        A = 3.0 * M + Q * Q / (2.0 * M)
        return 0.5 * (A + np.sqrt(A * A - 8.0 * Q * Q))

    @property
    def bc(self) -> float:
        return 1.0 / np.sqrt(self.Vnull(self.rph))

    @property
    def fo(self) -> float:
        return float(self.f(self.ro))

    @property
    def bmax(self) -> float:
        return np.sqrt(self.R2(self.ro) / self.fo)

    @property
    def rho_c(self) -> float:
        return self.bc / self.bmax

    @property
    def alpha0(self) -> float:
        return float(np.arcsin(self.rho_c))

    def Vnull_pp(self, r: float) -> float:
        # Exact second derivative for V=(r-rp)/(r^2(r-rm)).
        rp, rm = self.rp, self.rm
        num = 2.0 * (3*r**3 - 3*r*r*rm - 6*r*r*rp + r*rm*rm + 8*r*rm*rp - 3*rm*rm*rp)
        den = r**4 * (r-rm)**3
        return num / den

    @property
    def kappa(self) -> float:
        return -0.5 * self.bc**2 * self.Vnull_pp(self.rph)

    @property
    def Clog(self) -> float:
        r = self.rph
        return (self.rp / r) ** 2 * self.f(r) ** 3 / (self.fo**2 * self.M * np.sqrt(self.kappa))


# Table III, fine-grid selected times. Units are rad per unit perturbation amplitude.
HARMONICS = {
    0.0: (2.57719e-6, -8.98318e-4, 5.63734e-4),
    20.0: (2.79065e-4, -2.42285e-3, -2.68535e-5),
    60.0: (2.11309e-4, -5.73e-7, 4.33e-6),
    150.0: (1.87784e-4, -1.07e-8, 1.16e-9),
}


def alpha1_from_harmonics(zeta, A1, A2, A3):
    """Resolved odd screen response through m=3, Eqs. (58), (76)."""
    zeta = np.asarray(zeta, dtype=float)
    return A1*np.sin(zeta) + A2*np.sin(2*zeta) + A3*np.sin(3*zeta)


def shape_norm(A2: float, A3: float) -> float:
    """Eq. (71) for the resolved symmetry-adapted m=2,3 coefficients."""
    return float(np.hypot(A2, A3))


def screen_xy(zeta, alpha0: float, alpha1, epsilon: float = 1.0):
    """First-order direction-cosine screen coordinates from Eq. (79)."""
    zeta = np.asarray(zeta, dtype=float)
    alpha1 = np.asarray(alpha1, dtype=float)
    rho = np.sin(alpha0) + epsilon * alpha1 * np.cos(alpha0)
    return rho*np.cos(zeta), rho*np.sin(zeta)


class RadiativeProfile:
    """Equation-driven stationary profile from Eqs. (81)-(86)."""

    def __init__(self, geom: Geometry | None = None, order: int = 192, match_frac: float = 1e-4):
        self.g = geom or Geometry()
        self.order = int(order)
        self.match_frac = float(match_frac)
        self._gx, self._gw = leggauss(self.order)
        self._Bminus = None
        self._Bplus = None

    def _integrand(self, r, b, s):
        g = self.g
        q = np.maximum(1.0 - b*b*g.Vnull(r), 0.0)
        sq = np.sqrt(q)
        Xi = np.sqrt(np.maximum(1.0-g.f(r), 0.0)) * sq
        num = (g.rp/r)**2 * g.f(r)**3
        den = g.fo**2 * (1.0+s*Xi)**3 * sq * g.M
        return num/den

    def _gl_integral(self, lo, hi, fn):
        if hi <= lo:
            return 0.0
        mid = 0.5*(lo+hi)
        half = 0.5*(hi-lo)
        x = mid + half*self._gx
        return float(half*np.dot(self._gw, fn(x)))

    def _captured_direct(self, b):
        g = self.g
        eps = 1e-10*g.M
        return self._gl_integral(g.rp+eps, g.ro, lambda r: self._integrand(r,b,+1.0))

    def _turning_radius(self, b):
        g = self.g
        fn = lambda r: 1.0 - b*b*g.Vnull(r)
        return brentq(fn, g.rph*(1.0+1e-12), g.ro, maxiter=100)

    def _escape_branch(self, b, s):
        g = self.g
        rt = self._turning_radius(b)
        umax = np.sqrt(max(g.ro-rt, 0.0))
        # r = rt + u^2 removes the q^{-1/2} endpoint singularity.
        def fu(u):
            r = rt + u*u
            return self._integrand(r,b,s) * 2.0*u
        return self._gl_integral(0.0, umax, fu)

    def direct_intensity_b(self, b):
        g = self.g
        if b < 0 or b > g.bmax:
            return 0.0
        if b < g.bc:
            return self._captured_direct(b)
        if b > g.bc:
            return self._escape_branch(b,-1.0) + self._escape_branch(b,+1.0)
        return np.inf

    def _ensure_match_constants(self):
        if self._Bminus is not None:
            return
        g = self.g
        for sign, attr in ((-1.0,"_Bminus"),(+1.0,"_Bplus")):
            b = g.bc*(1.0 + sign*self.match_frac)
            I = self.direct_intensity_b(b)
            db = abs(1.0 - (b/g.bc)**2)
            B = I - g.Clog*np.log(1.0/db)
            setattr(self, attr, float(B))

    def intensity_rho(self, rho):
        """Dimensionless I_b(rho), using direct quadrature and Eq. (84) near rho_c."""
        self._ensure_match_constants()
        g = self.g
        arr = np.atleast_1d(np.asarray(rho, dtype=float))
        out = np.zeros_like(arr)
        for i, rr in enumerate(arr):
            if rr < 0.0 or rr > 1.0:
                out[i] = 0.0
                continue
            frac = rr/g.rho_c - 1.0
            if abs(frac) < self.match_frac:
                db = abs(1.0 - (rr/g.rho_c)**2)
                if db == 0.0:
                    db = np.finfo(float).tiny
                B = self._Bminus if frac < 0 else self._Bplus
                out[i] = g.Clog*np.log(1.0/db) + B
            else:
                out[i] = self.direct_intensity_b(rr*g.bmax)
        return out if np.ndim(rho) else float(out[0])

    def sampled_profile(self, n_outer=260, n_critical=280, critical_span=0.04):
        """Nonuniform radial grid clustered about rho_c."""
        rc = self.g.rho_c
        left0 = max(0.0, rc-critical_span)
        right1 = min(1.0, rc+critical_span)
        left = np.linspace(0.0, left0, n_outer//2, endpoint=False)
        dmin = 1e-8*rc
        dmax = critical_span
        d = np.geomspace(dmin, dmax, n_critical//2)
        crit_left = rc-d[::-1]
        crit_right = rc+d
        right = np.linspace(right1, 1.0, n_outer//2)
        rho = np.unique(np.concatenate([left, crit_left, crit_right, right]))
        rho = rho[(rho>=0.0)&(rho<=1.0)]
        return rho, self.intensity_rho(rho)

    def convolve(self, rho_eval, rho_src, intensity_src, eta_psf, chunk=64):
        """Eq. (85), evaluated in chunks using exponentially scaled I0."""
        g = self.g
        rho_eval = np.asarray(rho_eval, dtype=float)
        rho_src = np.asarray(rho_src, dtype=float)
        intensity_src = np.asarray(intensity_src, dtype=float)
        fwhm = eta_psf*(2.0*g.rho_c)
        sigma = fwhm/(2.0*np.sqrt(2.0*np.log(2.0)))
        out = np.empty_like(rho_eval)
        for start in range(0, rho_eval.size, chunk):
            rr = rho_eval[start:start+chunk,None]
            rp = rho_src[None,:]
            z = rr*rp/(sigma*sigma)
            kernel = (rp/(sigma*sigma))*np.exp(-0.5*((rr-rp)/sigma)**2)*i0e(z)
            out[start:start+chunk] = np.trapezoid(kernel*intensity_src[None,:],rho_src,axis=1)
        return out
