from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from paper_equations import Geometry, HARMONICS, RadiativeProfile, alpha1_from_harmonics, screen_xy, shape_norm  # noqa: E402


def _save(fig, stem: str, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out / f"{stem}.{ext}", bbox_inches="tight", dpi=300 if ext == "png" else None)
    plt.close(fig)


def fig02(out: Path):
    g = Geometry()
    A1,A2,A3 = HARMONICS[20.0]
    zeta = np.linspace(0,2*np.pi,721)
    full = alpha1_from_harmonics(zeta,A1,A2,A3)
    shape = alpha1_from_harmonics(zeta,0.0,A2,A3)
    x0 = g.rho_c*np.cos(zeta); y0 = g.rho_c*np.sin(zeta)
    xf,yf = screen_xy(zeta,g.alpha0,full)
    xs,ys = screen_xy(zeta,g.alpha0,shape)

    fig, ax = plt.subplots(figsize=(5.2,5.2))
    ax.fill(x0,y0,alpha=0.15)
    ax.plot(x0,y0,label="stationary EMD circle")
    ax.plot(xf,yf,label="observer-frame curve")
    ax.plot(xs,ys,label="recentered intrinsic curve")
    ax.set_aspect("equal")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.legend(frameon=False,fontsize=8)
    _save(fig,"fig02_observer_plane_curve",out)

    nodes=np.array([3*np.pi/16,np.pi/4,5*np.pi/16])
    af=alpha1_from_harmonics(nodes,A1,A2,A3)
    ash=alpha1_from_harmonics(nodes,0.0,A2,A3)
    x0n=g.rho_c*np.cos(nodes); y0n=g.rho_c*np.sin(nodes)
    xfn,yfn=screen_xy(nodes,g.alpha0,af)
    xsn,ysn=screen_xy(nodes,g.alpha0,ash)
    fig,ax=plt.subplots(figsize=(5.2,5.2))
    ax.plot(x0n,y0n,"o-",label="stationary EMD circle")
    ax.plot(xfn,yfn,"o-",label="observer-frame curve")
    ax.plot(xsn,ysn,"o-",label="recentered intrinsic curve")
    ax.set_aspect("equal")
    ax.set_xlim(0.20,0.30); ax.set_ylim(0.20,0.30)
    ax.set_xlabel(r"$X=\sin\alpha\cos\zeta$")
    ax.set_ylabel(r"$Y=\sin\alpha\sin\zeta$")
    ax.legend(frameon=False,fontsize=8)
    _save(fig,"fig02_zoomed_arc",out)


def fig04_selected(out: Path):
    times=np.array(sorted(HARMONICS))
    a1=np.array([HARMONICS[t][0] for t in times])
    shape=np.array([shape_norm(HARMONICS[t][1],HARMONICS[t][2]) for t in times])
    fig,ax=plt.subplots(figsize=(6.6,4.0))
    ax.semilogy(times,np.abs(a1),"o-",label=r"$|A_1|$")
    ax.semilogy(times,shape,"o-",label=r"$S_{shape}$")
    ax.set_xlabel(r"Observer time $t_o/M$")
    ax.set_ylabel(r"Magnitude [rad/$\epsilon$]")
    ax.legend(frameon=False)
    _save(fig,"fig04_selected_pointing_shape",out)


def fig05(out: Path):
    g=Geometry()
    rp=RadiativeProfile(g)
    rho_src_raw,I_src_raw=rp.sampled_profile(n_outer=300,n_critical=500,critical_span=0.04)
    rho_src=np.linspace(0.0,1.0,20001)
    I_src=np.interp(rho_src,rho_src_raw,I_src_raw)
    norm=rp.intensity_rho(0.8*g.rho_c)

    rho_a=np.concatenate([
        np.linspace(0.72*g.rho_c,0.995*g.rho_c,120),
        np.linspace(1.005*g.rho_c,1.35*g.rho_c,140),
    ])
    I_a=rp.intensity_rho(rho_a)/norm
    fig,ax=plt.subplots(figsize=(6.6,4.0))
    ax.plot(rho_a/g.rho_c,I_a)
    ax.axvline(1.0,linestyle=":")
    ax.set_xlabel(r"Screen radius $\rho/\rho_c$")
    ax.set_ylabel(r"Bolometric intensity / $I(0.8\rho_c)$")
    _save(fig,"fig05a_optically_thin_profile",out)

    etas=[0.005,0.01,0.02,0.05,0.10]
    rho_eval=np.linspace(0.75*g.rho_c,1.45*g.rho_c,650)
    fig,ax=plt.subplots(figsize=(6.6,4.0))
    rows=[]
    for eta in etas:
        conv_raw=rp.convolve(rho_eval,rho_src,I_src,eta)
        k0=int(np.argmax(conv_raw))
        local=np.linspace(max(0.0,rho_eval[k0]-0.004*g.rho_c), min(1.0,rho_eval[k0]+0.004*g.rho_c), 401)
        local_conv=rp.convolve(local,rho_src,I_src,eta)
        kl=int(np.argmax(local_conv))
        ridge=local[kl]
        bias=(ridge/g.rho_c-1.0)
        rows.append((eta,ridge,bias))
        conv=conv_raw/conv_raw.max()
        ax.plot(rho_eval/g.rho_c,conv,label=f"FWHM/Dc = {eta:.3f}")
        ax.plot([ridge/g.rho_c],[local_conv[kl]/conv_raw.max()],"o")
    ax.axvline(1.0,linestyle=":")
    ax.set_xlabel(r"Screen radius / $\rho_c$")
    ax.set_ylabel("PSF-convolved intensity / peak")
    ax.legend(frameon=False,fontsize=8)
    _save(fig,"fig05c_resolution_profiles",out)

    eta=0.05
    rho_img=np.linspace(0.0,0.60,700)
    conv=rp.convolve(rho_img,rho_src,I_src,eta)
    conv/=conv.max()
    n=420
    xy=np.linspace(-0.55,0.55,n)
    X,Y=np.meshgrid(xy,xy,indexing="xy")
    R=np.sqrt(X*X+Y*Y)
    image=np.interp(R,rho_img,conv,left=conv[0],right=0.0)
    fig,ax=plt.subplots(figsize=(5.2,5.2))
    ax.imshow(image,extent=[xy[0],xy[-1],xy[0],xy[-1]],origin="lower")
    th=np.linspace(0,2*np.pi,721)
    ax.plot(g.rho_c*np.cos(th),g.rho_c*np.sin(th),linestyle="--",label="geometric critical curve")
    ridge=rho_img[np.argmax(conv)]
    ax.plot(ridge*np.cos(th),ridge*np.sin(th),label="brightness ridge")
    ax.set_aspect("equal")
    ax.set_xlabel("X"); ax.set_ylabel("Y")
    ax.legend(frameon=False,fontsize=8)
    _save(fig,"fig05b_gaussian_resolved_image",out)

    out.mkdir(parents=True,exist_ok=True)
    with open(out/"fig05_ridge_biases.csv","w",encoding="utf-8") as f:
        f.write("eta_psf,rho_ridge,fractional_bias\n")
        for eta,ridge,bias in rows:
            f.write(f"{eta:.6g},{ridge:.12g},{bias:.12g}\n")


def main():
    p=argparse.ArgumentParser(description="Reproduce P3B reference calculations.")
    p.add_argument("--figure",choices=["2","4","5","all"],default="all")
    p.add_argument("--out",type=Path,default=ROOT/"output")
    a=p.parse_args()
    funcs={"2":fig02,"4":fig04_selected,"5":fig05}
    if a.figure=="all":
        for fn in funcs.values():
            fn(a.out)
    else:
        funcs[a.figure](a.out)

if __name__=="__main__":
    main()
