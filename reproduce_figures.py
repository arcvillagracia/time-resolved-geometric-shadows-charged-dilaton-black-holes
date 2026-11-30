"""Reproduce the seven figures of the paper.
Author: Al Rey Villagracia, Department of Physics, De La Salle University.
Time-dependent evaluated quantities are provided in reference/evaluated_quantities.json;
stationary radiative quantities are evaluated directly from the equations.
"""
from __future__ import annotations
import argparse,json,math,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Circle,Patch
from matplotlib.lines import Line2D
from matplotlib.collections import Collection
from scipy.interpolate import PchipInterpolator
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
from stationary_transfer import RadiativeBaseline,stationary_context,integrate_piecewise_spline
BLUE='#0072B2'; ORANGE='#E69F00'; TEAL='#009E73'; PURPLE='#CC79A7'; GREY='#666666'; BLACK='#222222'; DARK='#1f1f1f'
D=json.loads((ROOT/'reference/evaluated_quantities.json').read_text())
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,'legend.fontsize':8,'axes.linewidth':1.4,'pdf.fonttype':42,'ps.fonttype':42})
def save(fig,stem,out):
    for a in fig.findobj():
        if isinstance(a,Line2D):
            if a.get_linewidth()>0: a.set_linewidth(max(1.4,a.get_linewidth()))
            if a.get_marker() not in (None,'','None','none',' ') and a.get_markeredgewidth()>0: a.set_markeredgewidth(max(1.4,a.get_markeredgewidth()))
        elif isinstance(a,Patch):
            if a.get_linewidth()>0: a.set_linewidth(max(1.4,a.get_linewidth()))
        elif isinstance(a,Collection):
            w=a.get_linewidths()
            if len(w): a.set_linewidths([max(1.4,v) if v>0 else 0 for v in w])
    out.mkdir(parents=True,exist_ok=True)
    for ext in ('pdf','png','svg'): fig.savefig(out/f'{stem}.{ext}',bbox_inches='tight',dpi=300 if ext=='png' else None)
    plt.close(fig)

def fig1(out):
    sets={}
    for name,dx in [('coarse','015'),('medium','0075'),('fine','00375')]:
        d={"screen_response":D["future_response"][dx]}
        z=np.array([float(r['zeta']) for r in d['screen_response']])
        a=np.array([float(r['alpha1_final']) for r in d['screen_response']])
        sets[name]=(z,a)
    z=sets['fine'][0]
    if not all(np.allclose(z,sets[k][0]) for k in sets): raise RuntimeError('grid angle mismatch')
    fine=sets['fine'][1]; med=sets['medium'][1]; coarse=sets['coarse'][1]
    fig=plt.figure(figsize=(6.9,5.5),constrained_layout=True)
    gs=GridSpec(2,1,figure=fig,height_ratios=[2.5,1.25])
    ax=fig.add_subplot(gs[0,0])
    ax.plot(z,1e3*fine,marker='o',markersize=3.5,linewidth=1.7,label=r'finest grid $\Delta r_*/M=0.0375$')
    ax.set_ylabel(r'$\alpha_1$ [$10^{-3}$ rad/$\epsilon$]')
    ax.set_xticks([0,np.pi/2,np.pi,3*np.pi/2,2*np.pi])
    ax.set_xticklabels([])
    ax.grid(alpha=.20)
    ax.legend(frameon=False,loc='upper right')
    ax.text(0.01,0.97,'a',transform=ax.transAxes,va='top',fontweight='bold')
    ax2=fig.add_subplot(gs[1,0],sharex=ax)
    ax2.plot(z,1e6*np.abs(coarse-fine),linewidth=1.5,label='coarse - fine')
    ax2.plot(z,1e6*np.abs(med-fine),linewidth=1.5,label='medium - fine')
    ax2.set_ylabel(r'$|\Delta\alpha_1|$ [$10^{-6}$ rad/$\epsilon$]')
    ax2.set_xlabel(r'Screen position angle $\zeta$')
    ax2.set_xticks([0,np.pi/2,np.pi,3*np.pi/2,2*np.pi])
    ax2.set_xticklabels([r'$0$',r'$\pi/2$',r'$\pi$',r'$3\pi/2$',r'$2\pi$'])
    ax2.grid(alpha=.20)
    ax2.legend(frameon=False,ncol=2,loc='upper right')
    ax2.text(0.01,0.94,'b',transform=ax2.transAxes,va='top',fontweight='bold')
    save(fig,'figure_1',out)
    plt.close(fig)

def fig2(out):
    alpha0=float(D['alpha0']); s20=next(s for s in D['fine_time_response'] if abs(float(s['t_obs'])-20)<1e-12)
    z=np.array([float(r['zeta']) for r in s20['response']]); a1=np.array([float(r['alpha1']) for r in s20['response']])
    m1=next(m for m in s20['modes'] if int(m['m'])==1); A1=float(m1['sine_A_m']); B1=float(m1['cosine_B_m'])
    shape=a1-A1*np.sin(z)-B1*np.cos(z); s0=math.sin(alpha0); c0=math.cos(alpha0)
    rho0=np.full_like(z,s0); rhof=s0+c0*a1; rhos=s0+c0*shape
    xy=lambda rho:(rho*np.cos(z),rho*np.sin(z)); X0,Y0=xy(rho0); Xf,Yf=xy(rhof); Xs,Ys=xy(rhos)
    idx=int(np.argmin(np.abs(z-np.pi/4))); arc=np.array([(idx-1)%len(z),idx,(idx+1)%len(z)]); arc.sort()
    close=lambda v:np.r_[v,v[0]]
    fig,axs=plt.subplots(1,2,figsize=(7.15,3.25),constrained_layout=True,gridspec_kw={'width_ratios':[.86,1.35]})
    ax=axs[0]; ax.fill(close(Xf),close(Yf),facecolor=DARK,edgecolor='none',alpha=.94); ax.plot(close(X0),close(Y0),'--',lw=1,color=GREY); ax.plot(close(Xf),close(Yf),lw=1.2,color=BLUE); ax.scatter(Xf,Yf,s=5,facecolor='white',edgecolor=BLUE,lw=.45); ax.plot(Xf[arc],Yf[arc],lw=2.2,color=ORANGE); ax.set_aspect('equal','box'); lim=.374; ax.set_xlim(-lim,lim); ax.set_ylim(-lim,lim); ax.set_xlabel(r'$X$'); ax.set_ylabel(r'$Y$'); ax.set_title(r'True scale, $t_o=20M$',fontsize=8.5); ax.text(.03,.97,'a',transform=ax.transAxes,va='top',fontweight='bold'); ax.text(0,0,'captured\ndirections',ha='center',va='center',fontsize=7,color='white')
    ax=axs[1]
    for X,Y,ls,col,label,lw in [(X0,Y0,'--',GREY,'stationary EMD circle',1.2),(Xf,Yf,'-',BLUE,'observer-frame curve',1.45),(Xs,Ys,'-.',ORANGE,'recentered intrinsic curve',1.35)]: ax.plot(X[arc],Y[arc],ls=ls,color=col,lw=lw,label=label)
    ax.scatter(Xf[arc],Yf[arc],s=28,facecolor='white',edgecolor=BLUE,lw=.8,zorder=5); ax.scatter([Xf[idx]],[Yf[idx]],s=44,facecolor='white',edgecolor=ORANGE,lw=1.1,zorder=6)
    xs=np.concatenate([X0[arc],Xf[arc],Xs[arc]]); ys=np.concatenate([Y0[arc],Yf[arc],Ys[arc]]); span=max(xs.max()-xs.min(),ys.max()-ys.min()); pad=.10*span; cx=(xs.min()+xs.max())/2; cy=(ys.min()+ys.max())/2; ax.set_xlim(cx-span/2-pad,cx+span/2+pad); ax.set_ylim(cy-span/2-pad,cy+span/2+pad); ax.set_aspect('equal','box'); ax.set_xlabel(r'$X=\sin\alpha\cos\zeta$'); ax.set_ylabel(r'$Y=\sin\alpha\sin\zeta$'); ax.set_title(r'Evaluated zoom, $\zeta_*=\pi/4$',fontsize=8.5); ax.text(.015,.97,'b',transform=ax.transAxes,va='top',fontweight='bold'); ax.legend(frameon=False,loc='upper right'); ax.grid(alpha=.12)
    save(fig,'figure_2',out); plt.close(fig)

def fig3(out):
    snaps=D['medium_time_response']; times=np.array([float(s['t_obs']) for s in snaps]); zeta=np.array([float(x['zeta']) for x in snaps[0]['response']]); resp=np.array([[float(x['alpha1']) for x in s['response']] for s in snaps]); R=1e3*resp; vmax=float(np.max(np.abs(R)))
    fig,ax=plt.subplots(figsize=(6.7,3.75),constrained_layout=True); norm=TwoSlopeNorm(vmin=-vmax,vcenter=0,vmax=vmax); pc=ax.pcolormesh(times,zeta,R.T,shading='nearest',norm=norm,cmap='coolwarm'); ax.set_xlabel(r'Observer time $t_o/M$'); ax.set_ylabel(r'Screen angle $\zeta$'); ax.set_xticks(times); ax.set_yticks([0,np.pi/2,np.pi,3*np.pi/2,2*np.pi]); ax.set_yticklabels([r'$0$',r'$\pi/2$',r'$\pi$',r'$3\pi/2$',r'$2\pi$']); cb=fig.colorbar(pc,ax=ax,pad=.02); cb.set_label(r'$\alpha_1^{\rm past}$ [$10^{-3}$ rad/$\epsilon$]'); im=np.unravel_index(np.argmax(np.abs(resp)),resp.shape); ax.plot(times[im[0]],zeta[im[1]],'o',ms=6,mfc='none',mew=1.2); ax.annotate('largest evaluated response',xy=(times[im[0]],zeta[im[1]]),xytext=(65,.45*np.pi),arrowprops=dict(arrowstyle='->',lw=.8),fontsize=8)
    save(fig,'figure_3',out); plt.close(fig)

def fig4(out):
    snaps=D["medium_time_response"]
    times=np.array([float(s["t_obs"]) for s in snaps])
    A1=[]; chi=[]; shape=[]
    for s in snaps:
        modes=s['modes']
        A1.append(float(next(m for m in modes if m['m']==1)['sine_A_m']))
        chi.append(float(s['observer_local']['chi_rphi']))
        powers=[]
        for m in modes:
            if int(m['m'])>=2:
                powers.append(float(m['sine_A_m'])**2+float(m['cosine_B_m'])**2)
        shape.append(math.sqrt(sum(powers)))
    A1=np.array(A1); chi=np.array(chi); shape=np.array(shape)
    fig=plt.figure(figsize=(6.9,5.5),constrained_layout=True)
    gs=GridSpec(2,1,figure=fig,height_ratios=[1.7,1.7])
    ax=fig.add_subplot(gs[0,0])
    ax.plot(times,1e3*A1,marker='o',label=r'critical-curve dipole $A_1$')
    ax.plot(times,-1e3*chi,marker='s',label=r'camera pointing $-\chi_{r\varphi}/\epsilon$')
    ax.set_ylabel(r'Pointing-scale amplitude [$10^{-3}$ rad/$\epsilon$]')
    ax.set_xticks(times); ax.set_xticklabels([])
    ax.grid(alpha=.20); ax.legend(frameon=False)
    ax.text(0.01,0.97,'a',transform=ax.transAxes,va='top',fontweight='bold')
    ax2=fig.add_subplot(gs[1,0],sharex=ax)
    ax2.semilogy(times,np.abs(A1),marker='o',label=r'$|A_1|$ pointing')
    ax2.semilogy(times,shape,marker='s',label=r'$\mathcal{S}_{\mathrm{shape}}$ intrinsic deformation')
    ax2.set_xlabel(r'Observer time $t_o/M$')
    ax2.set_ylabel(r'Magnitude [rad/$\epsilon$]')
    ax2.set_xticks(times)
    ax2.grid(alpha=.20,which='both'); ax2.legend(frameon=False)
    ax2.text(0.01,0.97,'b',transform=ax2.transAxes,va='top',fontweight='bold')
    save(fig,'figure_4',out)
    plt.close(fig)

def fig5(out):
    model = RadiativeBaseline(n_gl=192)
    rho, I = model.sampled_profile(p=2.0,dmin=1e-9,dmatch=1e-4)
    logaudit = model.near_critical_audit(p=2.0)

    etas = [0.005,0.01,0.02,0.05,0.10]
    ridges = []
    profiles = {}
    for eta in etas:
        rr, yy = model.convolved_profile(eta,rho,I)
        pk,pkI = model.ridge(eta,rho,I)
        ridges.append({
            "eta_psf_fwhm_over_critical_diameter":eta,
            "rho_ridge":pk,
            "rho_ridge_over_rho_c":pk/model.rho_c,
            "fractional_ridge_bias":pk/model.rho_c-1.0,
            "peak_model_intensity":pkI,
        })
        profiles[eta]=(rr,yy/np.max(yy))

    fig = plt.figure(figsize=(7.15,6.4), constrained_layout=True)
    gs = fig.add_gridspec(2,2,height_ratios=[1.0,1.0])
    ax1=fig.add_subplot(gs[0,0]); ax2=fig.add_subplot(gs[0,1]); ax3=fig.add_subplot(gs[1,:])

    # (a) near-critical brightness, sampled directly. Normalize at rho=0.8 rho_c
    ref_r=0.8*model.rho_c
    ref_idx=int(np.argmin(abs(rho-ref_r)))
    In=I/I[ref_idx]
    x=rho/model.rho_c
    # plot only useful range; sparse markers denote actual evaluations
    mask=(x>=0.55)&(x<=1.45)
    ml=mask & (x<1.0); mr=mask & (x>1.0)
    ax1.plot(x[ml],In[ml],lw=1.25,color=BLUE,label=r"$j_{\rm bol}\propto r^{-2}$")
    ax1.plot(x[mr],In[mr],lw=1.25,color=BLUE)
    ids=np.where(mask)[0][::55]
    ax1.plot(x[ids],In[ids],"o",ms=2.4,mfc="white",mec=BLUE,mew=.75)
    ax1.axvline(1.0,color=GREY,lw=1.0,ls="--",label="geometric critical curve")
    ax1.set_yscale("log")
    ax1.set_xlabel(r"Screen radius $\rho/\rho_c$")
    ax1.set_ylabel(r"Bolometric intensity / $I(0.8\rho_c)$")
    ax1.set_title("Optically thin near-critical enhancement",fontsize=9)
    ax1.legend(frameon=False,fontsize=7,loc="upper right")
    ax1.text(0.02,0.96,"a",transform=ax1.transAxes,va="top",fontweight="bold")

    # (b) 2D model after eta=0.05 PSF, sampled on exact display grid
    eta_show=0.05
    rr,yy=profiles[eta_show]
    fr=PchipInterpolator(rr,yy,extrapolate=False)
    lim=0.56; nimg=401
    xy=np.linspace(-lim,lim,nimg); X,Y=np.meshgrid(xy,xy,indexing="xy"); Rad=np.hypot(X,Y)
    Z=np.where((Rad>=rr.min())&(Rad<=rr.max()),fr(np.clip(Rad,rr.min(),rr.max())),0.0)
    im=ax2.imshow(Z,origin="lower",extent=[-lim,lim,-lim,lim],cmap="viridis",interpolation="nearest",vmin=0,vmax=1)
    ax2.add_patch(Circle((0,0),model.rho_c,fill=False,ec="white",lw=1.1,ls="--"))
    pk_show=[q["rho_ridge"] for q in ridges if abs(q["eta_psf_fwhm_over_critical_diameter"]-eta_show)<1e-12][0]
    ax2.add_patch(Circle((0,0),pk_show,fill=False,ec=ORANGE,lw=1.2))
    ax2.set_aspect("equal")
    ax2.set_xlabel(r"$X$") ; ax2.set_ylabel(r"$Y$")
    ax2.set_title(r"Gaussian PSF: FWHM/$D_c=0.05$",fontsize=9)
    ax2.text(0.02,0.96,"b",transform=ax2.transAxes,va="top",color="white",fontweight="bold")
    cb=fig.colorbar(im,ax=ax2,fraction=0.046,pad=0.04); cb.set_label("Normalized intensity",fontsize=7); cb.ax.tick_params(labelsize=7)

    # (c) convolved radial profiles and ridge bias inset text
    cols=[PURPLE,TEAL,ORANGE,BLUE,BLACK]
    styles=["-","--","-.",":","-"]
    for eta,c,ls in zip(etas,cols,styles):
        rr,yy=profiles[eta]
        ax3.plot(rr/model.rho_c,yy,lw=1.2,color=c,ls=ls,label=fr"FWHM/$D_c={eta:.3f}$")
    ax3.axvline(1.0,color=GREY,lw=1.0,ls="--")
    for q,c in zip(ridges,cols):
        ax3.plot(q["rho_ridge_over_rho_c"],1.0,"o",ms=3.2,color=c)
    ax3.set_xlim(0.75,1.45); ax3.set_ylim(0,1.08)
    ax3.set_xlabel(r"Screen radius $\rho/\rho_c$")
    ax3.set_ylabel("PSF-convolved intensity / peak")
    ax3.set_title("Finite resolution moves the brightness ridge away from the geometric critical curve",fontsize=9)
    ax3.legend(frameon=False,ncol=3,fontsize=7,loc="upper right")
    ax3.text(0.01,0.96,"c",transform=ax3.transAxes,va="top",fontweight="bold")
    bias05=next(q["fractional_ridge_bias"] for q in ridges if abs(q["eta_psf_fwhm_over_critical_diameter"]-.05)<1e-12)
    bias10=next(q["fractional_ridge_bias"] for q in ridges if abs(q["eta_psf_fwhm_over_critical_diameter"]-.10)<1e-12)
    ax3.text(0.02,0.10,fr"ridge bias: {100*bias05:.2f}% at 0.05, {100*bias10:.2f}% at 0.10",transform=ax3.transAxes,fontsize=7)

    for ax in [ax1,ax3]:
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
        ax.tick_params(labelsize=7)
    ax2.tick_params(labelsize=7)

    save(fig,"figure_5",out)
    (out/"ridge_biases.json").write_text(json.dumps(ridges,indent=2)+"\n")

def fig6(out):
    rows=D['complete_transfer']; t=np.array([q['t_obs_over_M'] for q in rows])
    prior={q['t_obs_over_M']:q for q in D['transfer_comparisons']}
    sep=np.array([prior[float(x)]['separatrix_intrinsic_norm_m2_m3'] for x in t])
    sd=np.array([prior[float(x)]['combined_intrinsic_norm_m2_m3'] for x in t])
    full=np.array([q['complete_intrinsic_norm_m2_m3'] for q in rows])
    m2_sep=np.array([prior[float(x)]['separatrix_ridge_modes']['2'] for x in t])
    m2_sd=np.array([prior[float(x)]['combined_shift_plus_doppler_ridge_modes']['2'] for x in t])
    m2_full=np.array([q['complete_first_order_ridge_modes']['2'] for q in rows])
    gaps=np.array([.001,.002,.004])*100
    gap20=[q['complete_intrinsic_norm_m2_m3'] for q in D['critical_band_sensitivity'] if q['t_obs_over_M']==20.]
    gap60=[q['complete_intrinsic_norm_m2_m3'] for q in D['critical_band_sensitivity'] if q['t_obs_over_M']==60.]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'axes.linewidth':0.8})
    fig=plt.figure(figsize=(7.15,5.8)); gs=fig.add_gridspec(2,2,hspace=.38,wspace=.30)
    ax=fig.add_subplot(gs[0,0])
    ax.plot(t,1e3*m2_sep,'o-',color=BLUE,lw=1.35,ms=4,label='separatrix')
    ax.plot(t,1e3*m2_sd,'s--',color=ORANGE,lw=1.35,ms=4,label='+ source Doppler')
    ax.plot(t,1e3*m2_full,'^-.',color=TEAL,lw=1.4,ms=4,label='complete first order')
    ax.axhline(0,color=GREY,lw=.8); ax.set_xlabel(r'Observer time $t_o/M$'); ax.set_ylabel(r'$m=2$ ridge mode $[10^{-3}/\epsilon]$')
    ax.legend(frameon=False,fontsize=7.0); ax.text(.02,.96,'a',transform=ax.transAxes,va='top',fontweight='bold',fontsize=10); ax.spines[['top','right']].set_visible(False)
    ax=fig.add_subplot(gs[0,1])
    ax.semilogy(t,sep,'o-',color=BLUE,lw=1.35,ms=4,label='separatrix')
    ax.semilogy(t,sd,'s--',color=ORANGE,lw=1.35,ms=4,label='+ source Doppler')
    ax.semilogy(t,full,'^-.',color=TEAL,lw=1.4,ms=4,label='complete first order')
    ax.set_xlabel(r'Observer time $t_o/M$'); ax.set_ylabel(r'Intrinsic ridge norm $/\epsilon$'); ax.legend(frameon=False,fontsize=7.0)
    ax.annotate(r'$1.163\times$',xy=(20,full[1]),xytext=(31,3.8e-3),fontsize=7.1,arrowprops=dict(arrowstyle='-',lw=.7,color=GREY))
    ax.annotate(r'$118.1\times$',xy=(60,full[2]),xytext=(72,1.3e-3),fontsize=7.1,arrowprops=dict(arrowstyle='-',lw=.7,color=GREY))
    ax.text(.02,.96,'b',transform=ax.transAxes,va='top',fontweight='bold',fontsize=10); ax.spines[['top','right']].set_visible(False)
    ax=fig.add_subplot(gs[1,:])
    ax.plot(gaps,np.array(gap20)*1e3,'o-',color=TEAL,lw=1.35,ms=4,label=r'$t_o=20M$')
    ax.plot(gaps,np.array(gap60)*1e3,'s--',color=PURPLE,lw=1.35,ms=4,label=r'$t_o=60M$')
    ax.set_xlabel(r'Excluded half-band about $\rho_c$ [percent of $\rho_c$]'); ax.set_ylabel(r'Complete intrinsic ridge norm $[10^{-3}/\epsilon]$')
    ax.legend(frameon=False,ncol=2); ax.text(.012,.96,'c',transform=ax.transAxes,va='top',fontweight='bold',fontsize=10)
    ax.text(.52,.14,r'No interpolation across excluded band',transform=ax.transAxes,fontsize=7.4,color=GREY)
    ax.spines[['top','right']].set_visible(False)
    save(fig,"figure_6",out)

def fig7(out):
    d=D["opacity"]
    aph=np.array([0.,.001,.003,.01])
    ref=d['zero_opacity_reference']
    finite={(q['A_ph'],q['t_obs_over_M']):q for q in d['finite_opacity_results']}
    m2={};norm={}
    for t in (20.,60.):
     m2[t]=np.array([ref[str(t)]['complete_first_order_ridge_modes']['2']]+[finite[(float(a),t)]['complete_absorbed_ridge_modes']['2'] for a in aph[1:]])
     norm[t]=np.array([ref[str(t)]['complete_intrinsic_norm_m2_m3']]+[finite[(float(a),t)]['complete_intrinsic_norm_m2_m3'] for a in aph[1:]])
    # numerical envelope from critical-band sensitivity, authoritative A=0 is a point
    env={}
    for t in (20.,60.):
     lo=[norm[t][0]];hi=[norm[t][0]]
     for a in aph[1:]:
      qq=[q['complete_intrinsic_norm_m2_m3'] for q in d['critical_band_sensitivity'] if abs(q['A_ph']-a)<1e-15 and q['t_obs_over_M']==t]
      lo.append(min(qq));hi.append(max(qq))
     env[t]=(np.array(lo),np.array(hi))
    tr,ctx=stationary_context(aph,nseg=900)
    R=np.linspace(.345,.435,150)
    profiles={}
    for a in (0.,.003,.01):
     c=ctx[a];vals=np.array([integrate_piecewise_spline(c['left_spline'],c['right_spline'],tr,r,c['sigma'],0) for r in R])
     profiles[a]=vals/vals.max()
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'axes.linewidth':0.8})
    fig=plt.figure(figsize=(7.15,5.8));gs=fig.add_gridspec(2,2,hspace=.38,wspace=.32)
    ax=fig.add_subplot(gs[0,0])
    for a,col,ls in [(0.,BLUE,'-'),(.003,TEAL,'--'),(.01,PURPLE,'-.')]:
     ax.plot(R,profiles[a],ls,color=col,lw=1.35,label=rf'$A_{{\rm ph}}={a:g}$')
     ax.axvline(ctx[a]['ridge'],color=col,lw=.65,alpha=.55)
    ax.axvline(tr.rc,color=GREY,lw=.9,ls=':',label=r'geometric $\rho_c$')
    ax.set_xlabel(r'Screen radius $\rho$');ax.set_ylabel('Normalized convolved brightness');ax.legend(frameon=False,fontsize=6.9)
    ax.text(.02,.96,'a',transform=ax.transAxes,va='top',fontweight='bold',fontsize=10);ax.spines[['top','right']].set_visible(False)
    ax=fig.add_subplot(gs[0,1])
    ax.plot(aph,1e3*m2[20.],'o-',color=BLUE,lw=1.35,ms=4,label=r'$t_o=20M$')
    ax.plot(aph,1e3*m2[60.],'s--',color=ORANGE,lw=1.35,ms=4,label=r'$t_o=60M$')
    ax.axhline(0,color=GREY,lw=.8);ax.set_xlabel(r'Opacity amplitude $A_{\rm ph}=M\alpha_{\rm ph}$');ax.set_ylabel(r'Complete $m=2$ ridge mode $[10^{-3}/\epsilon]$')
    ax.legend(frameon=False);ax.text(.02,.96,'b',transform=ax.transAxes,va='top',fontweight='bold',fontsize=10);ax.spines[['top','right']].set_visible(False)
    ax=fig.add_subplot(gs[1,:])
    for t,col,mark,ls in [(20.,BLUE,'o','-'),(60.,ORANGE,'s','--')]:
     rat=norm[t]/norm[t][0];lo,hi=env[t];lo=lo/norm[t][0];hi=hi/norm[t][0]
     ax.fill_between(aph,lo,hi,color=col,alpha=.12,linewidth=0)
     ax.plot(aph,rat,mark+ls,color=col,lw=1.35,ms=4,label=rf'$t_o={int(t)}M$')
    ax.axhline(1,color=GREY,lw=.8,ls=':');ax.set_xlabel(r'Opacity amplitude $A_{\rm ph}=M\alpha_{\rm ph}$');ax.set_ylabel('Intrinsic ridge norm / zero-opacity value')
    ax.legend(frameon=False,ncol=2);ax.text(.012,.96,'c',transform=ax.transAxes,va='top',fontweight='bold',fontsize=10);ax.spines[['top','right']].set_visible(False)
    save(fig,"figure_7",out)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--figure',choices=['all']+[str(i) for i in range(1,8)],default='all')
    p.add_argument('--out',type=Path,default=ROOT/'output')
    args=p.parse_args()
    for i in range(1,8):
        if args.figure in ('all',str(i)): globals()[f'fig{i}'](args.out)
if __name__=='__main__': main()
