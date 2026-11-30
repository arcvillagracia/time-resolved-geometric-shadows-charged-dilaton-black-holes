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
    A1, A2, A3 = HARMONICS[20.0]
    zeta = np.linspace(0, 2*np.pi, 721)
    full = alpha1_from_harmonics(zeta, A1, A2, A3)
    shape = alpha1_from_harmonics(zeta, 0.0, A2, A3)
    x0 = g.rho_c*np.cos(zeta)
    y0 = g.rho_c*np.sin(zeta)
    xf, yf = screen_xy(zeta, g.alpha0, full)
    xs, ys = screen_xy(zeta, g.alpha0, shape)

    nodes = np.array([3*np.pi/16, np.pi/4, 5*np.pi/16])
    af = alpha1_from_harmonics(nodes, A1, A2, A3)
    ash = alpha1_from_harmonics(nodes, 0.0, A2, A3)
    x0n = g.rho_c*np.cos(nodes)
    y0n = g.rho_c*np.sin(nodes)
    xfn, yfn = screen_xy(nodes, g.alpha0, af)
    xsn, ysn = screen_xy(nodes, g.alpha0, ash)

    fig = plt.figure(figsize=(7.1, 3.6))
    gs = fig.add_gridspec(1, 2, wspace=0.30)
    ax = fig.add_subplot(gs[0, 0])
    ax.fill(x0, y0, color="0.18")
    ax.plot(x0, y0, linestyle="--", color="0.45", linewidth=1.0)
    ax.plot(xf, yf, linewidth=1.6)
    sel = (zeta >= nodes[0]) & (zeta <= nodes[-1])
    ax.plot(xf[sel], yf[sel], linewidth=2.2)
    ax.text(0.0, 0.0, "captured\ndirections", ha="center", va="center", color="white", fontsize=7)
    ax.set_title(r"True scale, $t_o=20M$", fontsize=9)
    ax.set_aspect("equal")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.text(0.02, 0.96, "a", transform=ax.transAxes, va="top", fontweight="bold")

    ax = fig.add_subplot(gs[0, 1])
    ax.plot(x0n, y0n, "--", color="0.45", label="stationary EMD circle")
    ax.plot(xfn, yfn, "o-", markersize=4, label="observer-frame curve")
    ax.plot(xsn, ysn, "o--", markersize=4, label="recentered intrinsic curve")
    ax.set_title(r"Evaluated zoom, $\zeta_*=\pi/4$", fontsize=9)
    ax.set_aspect("equal")
    ax.set_xlim(0.19, 0.31)
    ax.set_ylim(0.19, 0.31)
    ax.set_xlabel(r"$X=\sin\alpha\cos\zeta$")
    ax.set_ylabel(r"$Y=\sin\alpha\sin\zeta$")
    ax.legend(frameon=False, fontsize=7)
    ax.text(0.02, 0.96, "b", transform=ax.transAxes, va="top", fontweight="bold")
    _save(fig, "fig02_observer_plane_critical_curve", out)


def fig04_selected(out: Path):
    times = np.array(sorted(HARMONICS))
    a1 = np.array([HARMONICS[t][0] for t in times])
    shape = np.array([shape_norm(HARMONICS[t][1], HARMONICS[t][2]) for t in times])
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    ax.semilogy(times, np.abs(a1), "o-", label=r"$|A_1|$")
    ax.semilogy(times, shape, "o-", label=r"$S_{\rm shape}$")
    ax.set_xlabel(r"Observer time $t_o/M$")
    ax.set_ylabel(r"Magnitude [rad/$\epsilon$]")
    ax.legend(frameon=False)
    _save(fig, "fig04_selected_pointing_shape", out)


def _stationary_profile_data():
    g = Geometry()
    rp = RadiativeProfile(g)
    rho_src_raw, I_src_raw = rp.sampled_profile(n_outer=300, n_critical=500, critical_span=0.04)
    rho_src = np.linspace(0.0, 1.0, 20001)
    I_src = np.interp(rho_src, rho_src_raw, I_src_raw)
    norm = rp.intensity_rho(0.8*g.rho_c)
    etas = [0.005, 0.01, 0.02, 0.05, 0.10]
    rho_eval = np.linspace(0.75*g.rho_c, 1.45*g.rho_c, 650)
    profiles = []
    rows = []
    for eta in etas:
        conv_raw = rp.convolve(rho_eval, rho_src, I_src, eta)
        k0 = int(np.argmax(conv_raw))
        local = np.linspace(max(0.0, rho_eval[k0]-0.004*g.rho_c), min(1.0, rho_eval[k0]+0.004*g.rho_c), 401)
        local_conv = rp.convolve(local, rho_src, I_src, eta)
        kl = int(np.argmax(local_conv))
        ridge = local[kl]
        bias = ridge/g.rho_c - 1.0
        rows.append((eta, ridge, bias))
        profiles.append((eta, conv_raw/conv_raw.max(), ridge))
    return g, rp, rho_src, I_src, norm, rho_eval, profiles, rows


def fig05(out: Path):
    g, rp, rho_src, I_src, norm, rho_eval, profiles, rows = _stationary_profile_data()

    rho_a = np.concatenate([
        np.linspace(0.55*g.rho_c, 0.995*g.rho_c, 150),
        np.linspace(1.005*g.rho_c, 1.45*g.rho_c, 150),
    ])
    I_a = rp.intensity_rho(rho_a)/norm

    eta_img = 0.05
    rho_img = np.linspace(0.0, 0.60, 700)
    conv_img = rp.convolve(rho_img, rho_src, I_src, eta_img)
    conv_img /= conv_img.max()
    n = 420
    xy = np.linspace(-0.55, 0.55, n)
    X, Y = np.meshgrid(xy, xy, indexing="xy")
    R = np.sqrt(X*X + Y*Y)
    image = np.interp(R, rho_img, conv_img, left=conv_img[0], right=0.0)
    ridge_img = rho_img[np.argmax(conv_img)]

    fig = plt.figure(figsize=(7.2, 6.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.95], hspace=0.35, wspace=0.28)

    ax = fig.add_subplot(gs[0, 0])
    ax.semilogy(rho_a/g.rho_c, I_a, "o-", markersize=2.3, markevery=14)
    ax.axvline(1.0, linestyle="--", color="0.35", linewidth=1.0)
    ax.text(1.02, max(I_a)*0.55, "geometric critical curve", fontsize=6.8)
    ax.set_title("Optically thin near-critical enhancement", fontsize=9)
    ax.set_xlabel(r"Screen radius $\rho/\rho_c$")
    ax.set_ylabel(r"Bolometric intensity / $I(0.8\rho_c)$")
    ax.text(0.02, 0.96, "a", transform=ax.transAxes, va="top", fontweight="bold")

    ax = fig.add_subplot(gs[0, 1])
    im = ax.imshow(image, extent=[xy[0], xy[-1], xy[0], xy[-1]], origin="lower")
    th = np.linspace(0, 2*np.pi, 721)
    ax.plot(g.rho_c*np.cos(th), g.rho_c*np.sin(th), "--", color="white", linewidth=1.0)
    ax.plot(ridge_img*np.cos(th), ridge_img*np.sin(th), linewidth=1.2)
    ax.set_title(r"Gaussian PSF: FWHM/$D_c=0.05$", fontsize=9)
    ax.set_aspect("equal")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.text(0.02, 0.96, "b", transform=ax.transAxes, va="top", color="white", fontweight="bold")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Normalized intensity", fontsize=7)

    ax = fig.add_subplot(gs[1, :])
    line_styles = ["-", "--", "-.", ":", "-"]
    for (eta, conv, ridge), ls in zip(profiles, line_styles):
        ax.plot(rho_eval/g.rho_c, conv, linestyle=ls, label=f"FWHM/$D_c$ = {eta:.3f}")
        ax.plot([ridge/g.rho_c], [np.interp(ridge, rho_eval, conv)], "o", markersize=3)
    ax.axvline(1.0, linestyle="--", color="0.35", linewidth=1.0)
    ax.set_title("Finite resolution moves the brightness ridge away from the geometric critical curve", fontsize=9)
    ax.set_xlabel(r"Screen radius $\rho/\rho_c$")
    ax.set_ylabel("PSF-convolved intensity / peak")
    ax.legend(frameon=False, fontsize=6.5, ncol=3)
    ax.text(0.02, 0.96, "c", transform=ax.transAxes, va="top", fontweight="bold")
    _save(fig, "fig05_stationary_radiative_model", out)

    out.mkdir(parents=True, exist_ok=True)
    with open(out/"fig05_ridge_biases.csv", "w", encoding="utf-8") as f:
        f.write("eta_psf,rho_ridge,fractional_bias\n")
        for eta, ridge, bias in rows:
            f.write(f"{eta:.6g},{ridge:.12g},{bias:.12g}\n")


def main():
    p = argparse.ArgumentParser(description="Reproduce P3B reference calculations.")
    p.add_argument("--figure", choices=["2", "4", "5", "all"], default="all")
    p.add_argument("--out", type=Path, default=ROOT/"output")
    a = p.parse_args()
    funcs = {"2": fig02, "4": fig04_selected, "5": fig05}
    if a.figure == "all":
        for fn in funcs.values():
            fn(a.out)
    else:
        funcs[a.figure](a.out)


if __name__ == "__main__":
    main()
