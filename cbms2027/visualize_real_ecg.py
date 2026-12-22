"""Generate manuscript illustrations from the frozen real ECG cohort only.
Run on Roihu CPU. No data downloads, model training, synthetic signals, or
modification of the manifest. Displayed augmentations are forced on for
illustration, with the same operators used in training.
"""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import welch
from .augment import augment, detect_peaks, resample
from .data import read_signal
from .prepare_signals import digest

FS = 250
WIDTH = 4096
LEAD = 1  # lead II in canonical lead ordering
SR, AF = "426783006", "164889003"
BLUE, ORANGE, TEAL, PURPLE = "#184B80", "#C56D29", "#087F8C", "#7553A2"
plt.rcParams.update({"font.family":"DejaVu Serif", "font.size":8,
    "axes.labelsize":8,"axes.titlesize":9,"legend.fontsize":7,
    "axes.spines.top":False,"axes.spines.right":False,
    "pdf.fonttype":42,"savefig.dpi":400})

def trace_parameters(n, peaks, seed):
    # Replay the exact RNG draws of augment(..., probability=1).
    rng = np.random.default_rng(seed)
    rng.random()
    apex, height = rng.uniform(.1,.9), rng.uniform(.25,4)
    gain = np.interp(np.linspace(0,1,n), [0,apex,1], [1,height,1])
    rng = np.random.default_rng(seed)
    rng.random()
    phase = rng.uniform(0,2*np.pi)
    rr = np.diff(peaks)
    coeff = .8 + .5*(1+np.sin(2*np.pi*np.arange(len(rr))/len(rr)+phase))/2
    exact = coeff*rr
    exact *= rr.sum()/exact.sum()
    lengths = np.floor(exact).astype(int)
    lengths[np.argsort(-(exact-lengths))[:rr.sum()-lengths.sum()]] += 1
    mapped = np.r_[peaks[0],peaks[0]+np.cumsum(lengths)]
    return gain, coeff, lengths, mapped, float(apex), float(height), float(phase)

def select(df, category, seed):
    labels = [c for c in df.columns if c.isdigit()]
    pool = df.loc[df.fold.isin([2,3,4]) & df.units.str.lower().eq("mv") &
                  df.dataset.eq("ptb-xl")]
    # Use one source to avoid introducing a different instrument confound.
    if category=="SR-only":
        pool = pool.loc[pool[SR].eq(1) & pool[[c for c in labels if c!=SR]].eq(0).all(axis=1)]
    else:
        pool = pool.loc[pool[AF].eq(1)]
    pool=pool.sort_values("record_id").sample(frac=1,random_state=seed)
    rejected=[]
    for row in pool.itertuples(index=False):
        x=read_signal(row.path)
        if hasattr(row,"signal_sha256") and digest(x,row.fs)!=row.signal_sha256:
            raise ValueError(f"Signal hash mismatch: {row.record_id}")
        x=resample(x,row.fs,FS).astype(np.float32)
        start=max(0,(x.shape[1]-WIDTH)//2)
        x=x[:,start:start+WIDTH]
        # Predefined quality filters, no selection based on appearance or gain.
        if x.shape[1]<5*FS or np.abs(x).max()>20 or np.ptp(x[LEAD])<.05:
            rejected.append({"record_id":row.record_id,"reason":"predefined amplitude/duration filter"})
            continue
        p=detect_peaks(x,FS)
        if len(p)<3:
            rejected.append({"record_id":row.record_id,"reason":"STAR peak consensus failed"})
            continue
        outputs={}
        for mode in ("triangle","star","star_pc"):
            y,status=augment(x.copy(),FS,mode,np.random.default_rng(seed),probability=1.)
            if y.shape!=x.shape or not np.isfinite(y).all():
                raise RuntimeError(f"Invalid augmentation: {mode}")
            outputs[mode]=(y,status)
        if outputs["star"][1]!="accepted":
            rejected.append({"record_id":row.record_id,"reason":outputs["star"][1]})
            continue
        g,c,l,m,apex,h,phase=trace_parameters(x.shape[1],p,seed)
        np.testing.assert_allclose(outputs["triangle"][0],(x*g).astype(x.dtype),rtol=0,atol=0)
        # Reconstruct segment traces only to verify the illustration's anchors.
        expected=[x[:,:p[0]]]
        for a,b,n,k in zip(p[:-1],p[1:],l,c):
            expected.append(np.stack([np.interp(np.linspace(0,b-a-1,n),np.arange(b-a),v[a:b]) for v in x])*k)
        expected.append(x[:,p[-1]:])
        np.testing.assert_allclose(outputs["star"][0],np.concatenate(expected,axis=1).astype(x.dtype),rtol=0,atol=0)
        meta={"record_id":row.record_id,"dataset":row.dataset,"fold":int(row.fold),
              "category":category,"positive_labels":df.loc[df.record_id.eq(row.record_id),labels].iloc[0].loc[lambda s:s.eq(1)].index.tolist(),
              "fs":FS,"crop_start_samples":start,"samples":x.shape[1],"lead":"II",
              "seed":seed,"gain_apex_fraction":apex,"gain_height":h,"star_phase":phase,
              "augmentation_status":{k:v[1] for k,v in outputs.items()},
              "input_peaks_samples":p.tolist(),"mapped_segment_anchors_samples":m.tolist(),
              "rejected_before_selection":rejected}
        return x,outputs,p,g,c,l,m,meta
    raise RuntimeError(f"No suitable real PTB-XL {category} recording")

def save(fig,out,name):
    for suffix in ("pdf","png"):
        fig.savefig(out/f"{name}.{suffix}",bbox_inches="tight",pad_inches=.05)
    plt.close(fig)

def grid(ax):
    ax.grid(alpha=.22,lw=.5);ax.set_axisbelow(True)

def plot_single(sample,out):
    x,ys,p,g,c,l,m,meta=sample
    t=np.arange(x.shape[-1])/FS
    a=x[LEAD];s=ys["star"][0][LEAD];tri=ys["triangle"][0][LEAD]
    common=(min(a.min(),s.min(),tri.min()),max(a.max(),s.max(),tri.max()))
    margin=.08*(common[1]-common[0]);lim=(common[0]-margin,common[1]+margin)
    fig,ax=plt.subplots(3,1,figsize=(3.45,3.8),sharex=True,layout="constrained")
    ax[0].plot(t,a,color=BLUE,lw=.75);ax[0].scatter(p/FS,a[p],color=ORANGE,s=8,zorder=3)
    ax[0].set_title("(a) Recorded ECG and detected anchors",loc="left")
    for i,k in enumerate(c):
        color=[TEAL,PURPLE,ORANGE,BLUE][i%4]
        ax[0].axvline(p[i]/FS,color=color,alpha=.4,lw=.5)
        ax[1].plot(p[i:i+2]/FS,[k,k],color=color,lw=2.4)
        ax[2].axvspan(m[i]/FS,m[i+1]/FS,color=color,alpha=.10)
    ax[1].set(ylabel="Gain",ylim=(.75,1.35));ax[1].set_title("(b) STAR segment coefficients",loc="left")
    ax[2].plot(t,s,color=TEAL,lw=.75);ax[2].set_title("(c) STAR output (same duration)",loc="left")
    for i in (0,2):ax[i].set(ylabel="Lead II (mV)",ylim=lim)
    ax[2].set(xlabel="Time (s)",xlim=(0,t[-1]))
    for z in ax:grid(z)
    save(fig,out,"star_schematic")
    fig,ax=plt.subplots(figsize=(3.45,2),layout="constrained")
    ax.plot(t,a,color=BLUE,lw=.8,label="Original");ax.plot(t,s,color=ORANGE,lw=.8,label="STAR")
    ax.set(xlabel="Time (s)",ylabel="Lead II (mV)",xlim=(0,t[-1]),ylim=lim);ax.legend(ncol=2);grid(ax)
    save(fig,out,"star_overlay")
    fig,ax=plt.subplots(2,1,figsize=(3.45,2.7),sharex=True,layout="constrained")
    ax[0].plot(t,g,color=ORANGE,lw=1);ax[0].axhline(1,color="gray",ls="--",lw=.6)
    ax[0].set(ylabel="Gain");ax[0].set_title("(a) Realized triangular gain",loc="left")
    ax[1].plot(t,a,color=BLUE,lw=.8,label="Original");ax[1].plot(t,tri,color=ORANGE,lw=.8,label="Triangle")
    ax[1].set(xlabel="Time (s)",ylabel="Lead II (mV)",xlim=(0,t[-1]),ylim=lim)
    ax[1].set_title("(b) Recorded and modulated ECG",loc="left");ax[1].legend(ncol=2)
    for z in ax:grid(z)
    save(fig,out,"triangle")

def comparison(samples,out):
    fig,ax=plt.subplots(4,2,figsize=(7.1,5.5),sharex="col",sharey="col",layout="constrained")
    for j,(x,ys,p,g,c,l,m,meta) in enumerate(samples):
        t=np.arange(x.shape[-1])/FS
        for i,(name,signal,status,color) in enumerate([("Original",x,"recorded",BLUE)]+[
            (n,ys[k][0],ys[k][1],co) for n,k,co in [
                ("Multiply–Triangle","triangle",ORANGE),("STAR","star",TEAL),("STAR-PC","star_pc",PURPLE)]]):
            ax[i,j].plot(t,signal[LEAD],color=color,lw=.7)
            ax[i,j].set_title(f"{meta['category']} | {name}" if i==0 else name+(" (rejected; unchanged)" if status not in {"accepted","recorded"} else ""),loc="left")
            ax[i,j].set(ylabel="Lead II (mV)",xlim=(0,t[-1]));grid(ax[i,j])
        ax[-1,j].set_xlabel("Time (s)")
    save(fig,out,"real_ecg_comparison")
    # Same input and triangle on the same local time grid. STAR has its own warped time grid.
    fig,ax=plt.subplots(2,2,figsize=(7.1,4.0),layout="constrained")
    for j,(x,ys,p,g,c,l,m,meta) in enumerate(samples):
        k=len(p)//2; a=max(0,p[k]-int(.35*FS));b=min(x.shape[-1],p[k]+int(.50*FS))
        t=np.arange(a,b)/FS
        ax[0,j].plot(t,x[LEAD,a:b],color=BLUE,label="Original")
        ax[0,j].plot(t,ys["triangle"][0][LEAD,a:b],color=ORANGE,label="Triangle")
        ax[0,j].set(title=f"{meta['category']}: fixed anchor window",xlabel="Time (s)",ylabel="Lead II (mV)")
        ax[0,j].legend()
        for v,name,color in [(x,"Original",BLUE),(ys["triangle"][0],"Triangle",ORANGE)]:
            f,psd=welch(v[LEAD],fs=FS,nperseg=min(512,v.shape[-1]))
            ax[1,j].plot(f,10*np.log10(np.maximum(psd,1e-14)),color=color,label=name,lw=.9)
        ax[1,j].set(title="Welch power spectrum",xlabel="Frequency (Hz)",ylabel="Power (dB re 1 mV²/Hz)",xlim=(0,60))
        for z in ax[:,j]:grid(z)
    save(fig,out,"real_triangle_appendix")

# Prespecified gain grid across the implemented triangle range. This is an
# illustrative sensitivity analysis, not a severity-matched STAR comparison.
HEIGHTS = (.25, .5, 1., 2., 4.)
APEX = .5

class FixedTriangleRNG:
    """Supply deterministic, in-range values to the actual training operator."""
    def __init__(self, apex, height):
        self.values = iter((apex, height))
    def random(self):
        return 0.
    def uniform(self, low, high):
        value = next(self.values)
        if not low <= value <= high:
            raise ValueError("Gain parameters outside implementation bounds")
        return value

def gain_sensitivity(samples,out):
    fig,ax=plt.subplots(len(HEIGHTS)+1,2,figsize=(7.1,7.8),
                        sharex="col",layout="constrained")
    fig2,bx=plt.subplots(2,2,figsize=(7.1,4.5),layout="constrained")
    rows=[]
    colors=["#7553A2","#637080",BLUE,TEAL,ORANGE]
    for j,(x,ys,p,g,c,l,m,meta) in enumerate(samples):
        t=np.arange(x.shape[-1])/FS
        a=x[LEAD]
        ax[0,j].set_title(f"{meta['category']} | prescribed gain profiles",loc="left")
        ax[0,j].set_ylabel("Gain")
        all_y=[]
        for i,(h,color) in enumerate(zip(HEIGHTS,colors)):
            gain=np.interp(np.linspace(0,1,len(t)),[0,APEX,1],[1,h,1])
            y,status=augment(x.copy(),FS,"triangle",FixedTriangleRNG(APEX,h),probability=1.)
            if status!="accepted" or not np.isfinite(y).all() or y.shape!=x.shape:
                raise RuntimeError("Triangle gain sensitivity failed")
            np.testing.assert_array_equal(y,(x*gain).astype(x.dtype))
            all_y.append(y[LEAD])
            ax[0,j].plot(t,gain,color=color,lw=1,label=f"{h:g}")
            z=ax[i+1,j]
            z.plot(t,a,color="#aab2bb",lw=.65,label="Original")
            z.plot(t,y[LEAD],color=color,lw=.75,label="Modulated")
            z.set_title(f"Apex gain = {h:g}",loc="left")
            z.set_ylabel("Lead II (mV)")
            # Fixed window around the R anchor closest to the gain apex.
            peak=p[np.argmin(np.abs(p-APEX*(len(t)-1)))]
            left=max(0,peak-int(.35*FS));right=min(len(t),peak+int(.5*FS))
            bx[0,j].plot(t[left:right],y[LEAD,left:right],color=color,lw=.85,label=f"h={h:g}")
            f,psd=welch(y[LEAD],fs=FS,nperseg=min(512,y.shape[-1]))
            bx[1,j].plot(f,10*np.log10(np.maximum(psd,1e-14)),color=color,lw=.85,label=f"h={h:g}")
            rows.append({"record_id":meta["record_id"],"category":meta["category"],
                         "apex_fraction":APEX,"height":h,"lead":"II",
                         "relative_l2_change":float(np.linalg.norm(y[LEAD]-a)/np.linalg.norm(a)),
                         "rms_ratio":float(np.linalg.norm(y[LEAD])/np.linalg.norm(a)),
                         "minimum_sampled_gain":float(gain.min()),"maximum_sampled_gain":float(gain.max())})
        lo=min(v.min() for v in all_y+[a]);hi=max(v.max() for v in all_y+[a])
        pad=.05*(hi-lo)
        for z in ax[1:,j]:z.set_ylim(lo-pad,hi+pad)
        ax[0,j].legend(ncol=5,loc="upper center",fontsize=6)
        ax[1,j].legend(ncol=2,loc="upper right",fontsize=6)
        ax[-1,j].set_xlabel("Time (s)")
        for z in ax[:,j]:
            z.set_xlim(0,t[-1]);grid(z)
        bx[0,j].set(title=f"{meta['category']}: fixed anchor window",xlabel="Time (s)",ylabel="Lead II (mV)")
        bx[1,j].set(title="Welch power spectrum",xlabel="Frequency (Hz)",ylabel="Power (dB re 1 mV²/Hz)",xlim=(0,60))
        bx[0,j].legend(ncol=3,fontsize=6)
        for z in bx[:,j]:grid(z)
    save(fig,out,"triangle_gain_sensitivity")
    save(fig2,out,"triangle_gain_spectral")
    pd.DataFrame(rows).to_csv(out/"triangle_gain_descriptors.csv",index=False)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--seed",type=int,default=123)
    a=parser.parse_args()
    df=pd.read_csv(a.manifest,low_memory=False)
    if len(df)!=103438 or not df.record_id.is_unique or set(df.fold)!=set(range(5)):
        raise ValueError("Expected verified original_legacy17_cleanfolds_v1 cohort")
    if a.out.exists():raise FileExistsError(a.out)
    samples=[select(df,cat,a.seed) for cat in ("SR-only","AF-positive")]
    a.out.mkdir(parents=True)
    plot_single(samples[0],a.out);comparison(samples,a.out)
    gain_sensitivity(samples,a.out)
    report={"manifest_sha256":hashlib.sha256(a.manifest.read_bytes()).hexdigest(),
        "git_commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        "selection":"Seeded PTB-XL candidates in training folds of CV run 0; first passing fixed quality and STAR peak filters; illustration only; SR-only means repository label, not independently adjudicated normal ECG.",
        "examples":[s[-1] for s in samples],
        "controlled_triangle_sensitivity":{"apex_fraction":APEX,"heights":list(HEIGHTS),
            "interpretation":"Prespecified range; two records, not severity matched to STAR; no clinical or comparative inference."}}
    (a.out/"provenance.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)

if __name__=="__main__":main()
