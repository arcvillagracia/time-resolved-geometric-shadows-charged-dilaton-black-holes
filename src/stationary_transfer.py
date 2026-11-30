"""Stationary EMD geometry, transfer and circular Gaussian response.
Al Rey Villagracia, Department of Physics, De La Salle University.
Equations (81)-(86) and the finite-optical-depth extension in the paper.
Geometric units G=c=M=1 in the figure calculations.
"""
from __future__ import annotations
import math
from dataclasses import dataclass
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq,minimize_scalar
from scipy.special import i0e,ive
A_VALUES=np.array([0.0,0.001,0.003,0.01])

@dataclass(frozen=True)
class EMD:
    M: float
    Q: float
    a: float

    def __post_init__(self):
        if self.M <= 0:
            raise ValueError("M must be positive.")
        if self.a < 0:
            raise ValueError("Use a >= 0 without loss of generality.")
        if abs(self.Q) >= math.sqrt(1.0 + self.a*self.a) * self.M:
            raise ValueError("Require strict subextremality: |Q| < sqrt(1+a^2) M.")

    @property
    def gamma(self) -> float:
        return (1.0 - self.a*self.a) / (1.0 + self.a*self.a)

    @property
    def eta(self) -> float:
        return self.a*self.a / (1.0 + self.a*self.a)

    @property
    def delta(self) -> float:
        # exponent in V_null = f/R^2
        return (1.0 - 3.0*self.a*self.a) / (1.0 + self.a*self.a)

    @property
    def r_plus(self) -> float:
        disc = self.M*self.M - (1.0 - self.a*self.a)*self.Q*self.Q
        return self.M + math.sqrt(disc)

    @property
    def r_minus(self) -> float:
        return (1.0 + self.a*self.a)*self.Q*self.Q / self.r_plus

    def fminus(self, r: float) -> float:
        return 1.0 - self.r_minus/r

    def f(self, r: float) -> float:
        return (1.0 - self.r_plus/r) * self.fminus(r)**self.gamma

    def R(self, r: float) -> float:
        return r * self.fminus(r)**self.eta

    def phi(self, r: float) -> float:
        return self.a/(1.0 + self.a*self.a) * math.log(self.fminus(r))

    def A_t(self, r: float, horizon_regular: bool = False) -> float:
        if horizon_regular:
            return self.Q*(1.0/r - 1.0/self.r_plus)
        return self.Q/r

    @property
    def scalar_charge(self) -> float:
        # phi = D/r + O(r^-2)
        return -self.a*self.r_minus/(1.0 + self.a*self.a)

    @property
    def temperature(self) -> float:
        return (
            self.fminus(self.r_plus)**self.gamma
            / (4.0*math.pi*self.r_plus)
        )

    @property
    def horizon_area(self) -> float:
        return 4.0*math.pi*self.R(self.r_plus)**2

    def V_null(self, r: float) -> float:
        return self.f(r)/self.R(r)**2

    def sigma(self, r: float) -> float:
        """Numerator of the static light-ring equation d(f/R^2)/dr = 0."""
        ap = 1.0 + self.a*self.a
        return (
            2.0*ap*r*r
            - (3.0*ap*self.r_plus + (3.0-self.a*self.a)*self.r_minus)*r
            + 4.0*self.r_plus*self.r_minus
        )

    def photon_sphere_roots(self) -> tuple[float, float]:
        ap = 1.0 + self.a*self.a
        A = 3.0*ap*self.r_plus + (3.0-self.a*self.a)*self.r_minus
        D = A*A - 32.0*ap*self.r_plus*self.r_minus
        if D < -1e-13:
            raise RuntimeError("Unexpected negative photon-sphere discriminant.")
        D = max(D, 0.0)
        s = math.sqrt(D)
        return ((A-s)/(4.0*ap), (A+s)/(4.0*ap))

    def photon_sphere(self) -> float:
        candidates = [
            x for x in self.photon_sphere_roots()
            if x > self.r_plus*(1.0 + 1e-12)
        ]
        if not candidates:
            raise RuntimeError("No outer photon-sphere root found.")
        # Pick the unstable root, i.e. V'' < 0.
        unstable = [x for x in candidates if self.logV_second(x) < 0.0]
        if not unstable:
            raise RuntimeError("No unstable outer photon-sphere root found.")
        return max(unstable)

    def logV_second(self, r: float) -> float:
        rp, rm, d = self.r_plus, self.r_minus, self.delta
        return (
            2.0/r**2
            - rp*(2.0*r-rp)/(r*r*(r-rp)**2)
            - d*rm*(2.0*r-rm)/(r*r*(r-rm)**2)
        )

    def critical_impact_parameter(self) -> float:
        rc = self.photon_sphere()
        return self.R(rc)/math.sqrt(self.f(rc))


def make_model():
    bh = EMD(M=1.0, Q=0.8, a=1.0)
    ro = 12.0
    fo = bh.f(ro)
    Ro = bh.R(ro)
    rph = bh.photon_sphere()
    bc = bh.critical_impact_parameter()
    bmax = Ro / math.sqrt(fo)
    rho_c = bc / bmax
    return bh, ro, fo, Ro, rph, bc, bmax, rho_c


class RadiativeBaseline:
    def __init__(self, n_gl=192):
        self.bh, self.ro, self.fo, self.Ro, self.rph, self.bc, self.bmax, self.rho_c = make_model()
        self.rp = self.bh.r_plus
        self.xg, self.wg = leggauss(int(n_gl))

    def f(self, r):
        r = np.asarray(r)
        rm = self.bh.r_minus
        gam = self.bh.gamma
        return (1.0-self.rp/r) * (1.0-rm/r)**gam

    def R(self, r):
        r = np.asarray(r)
        rm = self.bh.r_minus
        eta = self.bh.eta
        return r * (1.0-rm/r)**eta

    def q(self, r, b):
        return 1.0 - b*b*self.f(r)/(self.R(r)**2)

    def _integrand(self, r, b, s, p=2.0):
        r = np.asarray(r)
        f = self.f(r)
        R = self.R(r)
        q = np.maximum(1.0-b*b*f/(R*R), 0.0)
        sq = np.sqrt(q)
        A = np.sqrt(np.maximum(1.0-f, 0.0))*sq
        denom = self.fo**2 * (1.0+s*A)**3 * np.maximum(sq, 1.0e-300)
        return (self.rp/r)**p * f**3 / denom

    def _gl(self, func, a, b):
        xx = 0.5*(b-a)*self.xg + 0.5*(a+b)
        return 0.5*(b-a)*float(np.sum(self.wg*func(xx)))

    def turning_radius(self, b):
        return brentq(
            lambda r: 1.0-b*b*self.bh.f(r)/(self.bh.R(r)**2),
            self.rph*(1.0+1.0e-13), self.ro, xtol=2.0e-14, rtol=2.0e-14,
        )

    def intensity_gl(self, b, p=2.0):
        """Fast fixed-quadrature intensity, accurate away from the logarithmic singularity."""
        if b <= 0.0 or b >= self.bmax:
            if b == 0.0:
                pass
            elif b >= self.bmax:
                return 0.0
        if b < self.bc:
            return self._gl(lambda r: self._integrand(r,b,+1,p), self.rp+1e-9, self.ro)
        if b > self.bc:
            rt = self.turning_radius(b)
            y1 = math.sqrt(self.ro-rt)
            Iout = self._gl(lambda y: self._integrand(rt+y*y,b,+1,p)*2.0*y, 0.0, y1)
            Iin = self._gl(lambda y: self._integrand(rt+y*y,b,-1,p)*2.0*y, 0.0, y1)
            return Iout + Iin
        return math.inf

    def intensity_quad(self, b, p=2.0):
        """Adaptive reference quadrature used in the near-critical audit."""
        def scalar_integrand(r, s):
            f = self.bh.f(float(r)); R = self.bh.R(float(r))
            q = max(1.0-b*b*f/(R*R), 1e-300)
            sq = math.sqrt(q)
            A = math.sqrt(max(1.0-f,0.0))*sq
            return (self.rp/r)**p * f**3/(self.fo**2*(1.0+s*A)**3*sq)

        if b < self.bc:
            val, _ = quad(lambda r: scalar_integrand(r,+1), self.rp+1e-10, self.ro,
                          points=[self.rph], epsabs=2e-10, epsrel=2e-10, limit=400)
            return float(val)
        if b > self.bc:
            rt = self.turning_radius(b)
            def gy(y, s):
                yy = y if y > 0.0 else 1e-14
                return scalar_integrand(rt+yy*yy,s)*2.0*yy
            ymax = math.sqrt(self.ro-rt)
            Iout = quad(lambda y: gy(y,+1), 0.0, ymax,
                        epsabs=2e-10, epsrel=2e-10, limit=400)[0]
            Iin = quad(lambda y: gy(y,-1), 0.0, ymax,
                       epsabs=2e-10, epsrel=2e-10, limit=400)[0]
            return float(Iout+Iin)
        return math.inf

    def intensity(self, b, p=2.0, near=2e-4):
        rel = abs(b/self.bc - 1.0)
        if rel < near:
            return self.intensity_quad(b,p)
        return self.intensity_gl(b,p)

    def log_coefficient(self, p=2.0):
        Vpp = self.bh.V_null(self.rph) * self.bh.logV_second(self.rph)
        kappa = -0.5*self.bc*self.bc*Vpp
        pref = (self.rp/self.rph)**p * self.bh.f(self.rph)**3/self.fo**2
        return pref/math.sqrt(kappa), kappa

    def near_critical_audit(self, p=2.0):
        ds = np.logspace(-6,-4,7)
        xin = np.log(1.0/ds)
        Iminus = np.array([self.intensity_quad(self.bc*(1.0-d),p) for d in ds])
        Iplus = np.array([self.intensity_quad(self.bc*(1.0+d),p) for d in ds])
        sin = np.polyfit(xin,Iminus,1)[0]
        sout = np.polyfit(xin,Iplus,1)[0]
        analytic, kappa = self.log_coefficient(p)
        return {
            "relative_offsets": ds.tolist(),
            "captured_side_intensity": Iminus.tolist(),
            "escaping_side_intensity": Iplus.tolist(),
            "fit_slope_captured": float(sin),
            "fit_slope_escaping": float(sout),
            "analytic_log_coefficient": float(analytic),
            "kappa": float(kappa),
            "relative_error_captured": float(abs(sin-analytic)/analytic),
            "relative_error_escaping": float(abs(sout-analytic)/analytic),
        }

    def sampled_profile(self, p=2.0, dmin=1e-9, dmatch=1e-4):
        """Profile with analytic logarithmic completion at the critical curve.

        The direct integral is evaluated down to |b/bc-1|=dmatch.  For smaller
        offsets the proven leading form C_log ln(1/d)+B_side is used, with each
        side matched continuously at dmatch.  This avoids treating the
        logarithmic singularity as a numerical quadrature problem.
        """
        rc = self.rho_c
        C, _ = self.log_coefficient(p)
        Im = self.intensity_quad(self.bc*(1.0-dmatch),p)
        Ip = self.intensity_quad(self.bc*(1.0+dmatch),p)
        Bm = Im - C*math.log(1.0/dmatch)
        Bp = Ip - C*math.log(1.0/dmatch)

        left = np.linspace(1e-5, rc*(1.0-0.08), 420, endpoint=False)
        drel = np.geomspace(dmin, 0.08, 640)
        near_left = rc*(1.0-drel[::-1])
        near_right = rc*(1.0+drel)
        right = np.linspace(rc*(1.0+0.08), 0.75, 800)
        rho = np.unique(np.concatenate([left,near_left,near_right,right]))
        I = np.empty_like(rho)
        for i,r in enumerate(rho):
            rel = r/rc - 1.0
            d = abs(rel)
            if d < dmatch:
                I[i] = C*math.log(1.0/d) + (Bm if rel < 0.0 else Bp)
            else:
                I[i] = self.intensity_gl(float(r*self.bmax),p)
        return rho, I

    @staticmethod
    def gaussian_radial_convolution(R, sigma, rho, I):
        z = R*rho/(sigma*sigma)
        # exp[-(R^2+r^2)/(2sigma^2)] I0(z)
        # = exp[-(R-r)^2/(2sigma^2)] i0e(z), stable for large z.
        kern = (rho/(sigma*sigma))*np.exp(-0.5*((R-rho)/sigma)**2)*i0e(z)
        return float(np.trapezoid(I*kern,rho))

    def convolved_profile(self, eta, rho, I, n=420):
        sigma = eta*(2.0*self.rho_c)/2.3548200450309493
        R = np.linspace(0.12,0.62,n)
        vals = np.array([self.gaussian_radial_convolution(float(x),sigma,rho,I) for x in R])
        return R, vals

    def ridge(self, eta, rho, I):
        sigma = eta*(2.0*self.rho_c)/2.3548200450309493
        # Coarse localization, then bounded scalar optimization.
        R = np.linspace(0.28,0.55,320)
        vals = np.array([self.gaussian_radial_convolution(float(x),sigma,rho,I) for x in R])
        j = int(np.argmax(vals))
        lo = R[max(0,j-2)]; hi = R[min(len(R)-1,j+2)]
        res = minimize_scalar(
            lambda x: -self.gaussian_radial_convolution(float(x),sigma,rho,I),
            bounds=(lo,hi), method="bounded", options={"xatol":2e-11},
        )
        return float(res.x), float(-res.fun)


def cumtrap(y,x):
    y=np.asarray(y,float);x=np.asarray(x,float)
    out=np.zeros_like(y)
    if len(y)>1: out[1:]=np.cumsum(0.5*(y[1:]+y[:-1])*np.diff(x))
    return out


class RadialKernel:
    def __init__(self, rc): self.rc = rc
    @staticmethod
    def _kernel(R, r, sigma, m):
        z = R*r/(sigma*sigma)
        return (r/(sigma*sigma))*np.exp(-0.5*((R-r)/sigma)**2)*ive(m,z)
    @staticmethod
    def _d2_5(fn, x, h):
        return (-fn(x+2*h)+16*fn(x+h)-30*fn(x)+16*fn(x-h)-fn(x-2*h))/(12*h*h)

class StaticAbsorbedProfile:
    def __init__(self,nseg=900):
        self.base=RadiativeBaseline(n_gl=192);self.nseg=int(nseg)
        self.rc=self.base.rho_c;self.bc=self.base.bc;self.bmax=self.base.bmax
        self.rp=self.base.rp;self.rph=self.base.rph;self.ro=self.base.ro;self.fo=self.base.fo
    def _coeff(self,r,b,sgn):
        r=np.asarray(r,float);f=self.base.f(r);R=self.base.R(r)
        q=np.maximum(1-b*b*f/(R*R),1e-300);sq=np.sqrt(q);aa=np.sqrt(np.maximum(1-f,0))*sq
        E=(self.rp/r)**2*f**3/(self.fo**2*(1+sgn*aa)**3*sq)
        K=(self.rph/r)**2*(1+sgn*aa)/(f*sq)
        return E,K
    @staticmethod
    def _trap(y,x): return float(np.trapezoid(y,x))
    def family(self,rho,A_values=A_VALUES):
        A_values=np.asarray(A_values,float);b=self.bmax*float(rho)
        if b<=0: b=0.0
        if b<self.bc:
            # Log spacing near the horizon and dense linear coverage around r_ph.
            ri=self.rp+1e-8
            g1=self.rp+np.geomspace(1e-8,max(self.rph-self.rp,1e-3),self.nseg//3)
            g2=np.linspace(max(ri,self.rph-.9),min(self.ro,self.rph+.9),self.nseg//3)
            g3=np.linspace(min(self.ro,self.rph+.9),self.ro,self.nseg//3)
            r=np.unique(np.clip(np.r_[g1,g2,g3],ri,self.ro));r.sort()
            E,K=self._coeff(r,b,+1)
            # optical depth from each emission point to observer
            rev=cumtrap(K[::-1],(-r[::-1]))[::-1]
            return np.array([self._trap(E*np.exp(-np.minimum(a*rev,745.0)),r) for a in A_values])
        if b>self.bc:
            rt=self.base.turning_radius(b);ymax=math.sqrt(self.ro-rt)
            y=np.linspace(0.0,ymax,self.nseg)
            # midpoint-safe values; first point is replaced by its small-y neighbour
            rr=rt+y*y;Ein,Kin=self._coeff(rr,b,-1);Eout,Kout=self._coeff(rr,b,+1)
            Ein=Ein*2*y;Kin=Kin*2*y;Eout=Eout*2*y;Kout=Kout*2*y
            if len(y)>1:
                for arr in (Ein,Kin,Eout,Kout): arr[0]=arr[1]
            tau_out=cumtrap(Kout,y);tau_out_total=float(tau_out[-1])
            # outbound emission at y is attenuated from y to ymax
            out_to_obs=tau_out_total-tau_out
            # inbound emission at y travels y->0 then entire outbound branch
            in_to_obs=cumtrap(Kin,y)+tau_out_total
            return np.array([self._trap(Eout*np.exp(-np.minimum(a*out_to_obs,745.0)),y)+
                             self._trap(Ein*np.exp(-np.minimum(a*in_to_obs,745.0)),y)
                             for a in A_values])
        return np.full(len(A_values),np.nan)
    def critical_limit(self,A_ph,n=5000):
        """Observed intensity on the exact critical limit for A_ph>0.

        Infinite optical depth in the near-photon segment drives the local
        radiation field to the photon-sphere source function.  We propagate
        that limiting value through the finite outgoing foreground to r_o.
        """
        A_ph=float(A_ph)
        if A_ph<=0: return math.inf
        fph=float(self.base.bh.f(self.rph))
        Sph=(self.rp/self.rph)**2/A_ph * fph**4/self.fo**2
        dr=np.geomspace(1e-10,self.ro-self.rph,int(n))
        r=self.rph+dr
        E,K=self._coeff(r,self.bc,+1); K=A_ph*K
        I=Sph
        for i in range(len(r)-1):
            h=r[i+1]-r[i]; em=.5*(E[i]+E[i+1]); km=.5*(K[i]+K[i+1]); tau=km*h
            if tau<1e-10: I += (em-km*I)*h
            else: I=I*math.exp(-tau)+(em/km)*(1-math.exp(-tau))
        return float(I)

    def grid(self,A_values=A_VALUES,dmin=2e-5):
        left=np.linspace(0.02,self.rc*(1-.06),160,endpoint=False)
        d=np.geomspace(dmin,.06,180)
        nearL=self.rc*(1-d[::-1]);nearR=self.rc*(1+d)
        right=np.linspace(self.rc*(1+.06),.75,260)
        rho=np.unique(np.r_[left,nearL,nearR,right]);vals=np.vstack([self.family(r,A_values) for r in rho])
        return rho,vals


def piecewise_splines(rho,vals,rc,gap=1e-5):
    left=rho<rc*(1-gap);right=rho>rc*(1+gap)
    return PchipInterpolator(rho[left],vals[left],extrapolate=False),PchipInterpolator(rho[right],vals[right],extrapolate=False)


def kernel(transfer,R,r,sigma,m): return transfer._kernel(float(R),np.asarray(r,float),float(sigma),int(m))

def integrate_piecewise_spline(sl,sr,transfer,R,sigma,m,domain=(0.02,.75),n=1800):
    rc=transfer.rc
    xl=np.linspace(domain[0],min(rc*(1-2e-5),domain[1]),n)
    xr=np.linspace(max(rc*(1+2e-5),domain[0]),domain[1],n)
    ans=0.0
    if xl[0]<xl[-1]: ans+=float(np.trapezoid(sl(xl)*kernel(transfer,R,xl,sigma,m),xl))
    if xr[0]<xr[-1]: ans+=float(np.trapezoid(sr(xr)*kernel(transfer,R,xr,sigma,m),xr))
    return ans


def stationary_context(A_values=A_VALUES,eta=.05,nseg=900):
    model=StaticAbsorbedProfile(nseg=nseg);transfer=RadialKernel(model.rc)
    rr,II=model.grid(A_values)
    sigma=eta*(2*transfer.rc)/2.3548200450309493
    out={}
    for ia,a in enumerate(A_values):
        sl,sr=piecewise_splines(rr,II[:,ia],transfer.rc)
        fn=lambda R: integrate_piecewise_spline(sl,sr,transfer,R,sigma,0)
        opt=minimize_scalar(lambda R:-fn(R),bounds=(transfer.rc*.85,transfer.rc*1.35),method='bounded',options={'xatol':1e-11})
        ridge=float(opt.x)
        h=max(1e-7,sigma*1e-3)
        d2=transfer._d2_5(fn,ridge,h)
        out[float(a)]={'ridge':ridge,'curvature':float(d2),'profile_rho':rr,'profile_I':II[:,ia],'left_spline':sl,'right_spline':sr,'sigma':sigma,'A_ph':float(a),'model':model,'critical_limit':(model.critical_limit(float(a)) if a>0 else None)}
    return transfer,out

