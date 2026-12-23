"""Paired ROC layout: aggregate curves left, class-specific curves right.

All coordinates are supplied by the evaluation code, not inferred from AUROCs.
The plotting routine never shifts, smooths, interpolates, or changes the curves.
Single-seed empirical paths and seed-averaged display-grid paths are distinguished
by their caller. Axes are linear, 0--1; class legends report the exact input AUCs.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = ['#0072B2','#D55E00','#009E73','#CC79A7','#8C510A','#4D4DCC',
          '#B2182B','#008B8B','#6A3D9A','#A6761D','#005A32','#E66101',
          '#2166AC','#B35806','#7B3294','#0571B0','#8B0000']
PATTERNS = ['-', (0,(5,2)), (0,(2,1.3)), (0,(6,2,1.2,2)),
            (0,(3,1.4,1,1.4)), (0,(8,2)), (0,(1,1.4)),
            (0,(4,2,1,2)), (0,(5,1.5,2,1.5)), (0,(2.5,2)),
            (0,(7,2,2,2)), (0,(3,1,3,2)), (0,(1.2,1,1.2,2)),
            (0,(5,2,1,1,1,2)), (0,(4,1)), (0,(2,2,5,2)), (0,(6,1.5,1,1.5))]


def plot_paired_roc(panels, labels, out, stem="figure9_cv_roc"):
    """Render up to three pool rows per page.

    panels: ordered mapping of panel names to dictionaries with:
        paths: [(FPR,TPR)] in class-label order, followed by macro and micro
        auc: exact AUCs (or means of exact seed-level AUCs), in the same order
        auc_sd: optional across-seed sample SD, same order
        bands: optional mapping {-2: (x,lower,upper), -1: (...)}
        polygons: optional original display-band polygons, for archived export
    """
    labels = list(labels)
    if not labels or len(set(labels)) != len(labels) or not panels:
        raise ValueError("Invalid ROC labels or empty panels")
    n = len(labels)
    if n > len(COLORS):
        raise ValueError("ROC layout supports up to 17 endpoints")
    for name, row in panels.items():
        if len(row["paths"]) != n+2 or np.shape(row["auc"]) != (n+2,):
            raise ValueError(f"{name}: mismatched ROC paths/AUCs")
        if not np.isfinite(row["auc"]).all() or np.any(np.asarray(row["auc"]) < 0) or np.any(np.asarray(row["auc"]) > 1):
            raise ValueError(f"{name}: invalid AUC")
        for x,y in row["paths"]:
            x,y = np.asarray(x),np.asarray(y)
            if (x.ndim != 1 or x.shape != y.shape or len(x) < 2 or
                not np.isfinite(x).all() or not np.isfinite(y).all() or
                np.min(x)<-1e-6 or np.max(x)>1+1e-6 or np.min(y)<-1e-6 or np.max(y)>1+1e-6 or
                np.any(np.diff(x)<-1e-7) or np.any(np.diff(y)<-1e-6)):
                raise ValueError(f"{name}: malformed ROC path")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    names = list(panels)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,
                         "pdf.fonttype":42,"path.simplify":False,
                         "axes.spines.top":True,"axes.spines.right":True})
    # Two distinct pages for six pools: larger plots and readable class legends.
    for start in range(0,len(names),3):
        subset=names[start:start+3]
        fig, axes=plt.subplots(len(subset),2,figsize=(10.5,3.2*len(subset)),
                               squeeze=False)
        for k,name in enumerate(subset):
            row=panels[name]
            left,right=axes[k]
            auc=np.asarray(row["auc"])
            sd=row.get("auc_sd")
            for ax in (left,right):
                ax.set(xlim=(0,1),ylim=(0,1),xticks=np.linspace(0,1,6),
                       yticks=np.linspace(0,1,6))
                ax.set_axisbelow(True)
                ax.grid(color="#e0e4e6",lw=.5)
                ax.plot([0,1],[0,1],color=".45",ls="--",lw=.8,zorder=1)
                ax.set_xlabel("False positive rate",fontsize=9)
                ax.set_ylabel("True positive rate",fontsize=9)
                ax.tick_params(labelsize=8)
            left.set_title(f"{name} — Micro/Macro ROC",loc="left",weight="bold",fontsize=11)
            right.set_title(f"{name} — Class-wise ROC",loc="left",weight="bold",fontsize=11)
            for polygon in row.get("polygons",[]):
                from matplotlib.patches import Polygon
                left.add_patch(Polygon(polygon,closed=True,facecolor=".2",alpha=.08,edgecolor="none"))
            for j,color,style,name_ in [(-1,"#0072B2","-","Micro-average"),
                                         (-2,"#D55E00","--","Macro-average")]:
                if j in row.get("bands",{}):
                    x,lower,upper=row["bands"][j]
                    left.fill_between(x,lower,upper,color=color,alpha=.12,lw=0)
                title=f"{name_} (AUROC = {auc[j]:.4f}"
                if sd is not None:
                    title+=f" ± {sd[j]:.4f}"
                left.plot(*row["paths"][j],color=color,ls=style,lw=1.6,label=title+")",zorder=3)
            left.legend(loc="lower right",fontsize=8,framealpha=.95,edgecolor=".85")
            handles={}
            for j in sorted(range(n),key=lambda j:auc[j],reverse=True):
                handles[j],=right.plot(*row["paths"][j],color=COLORS[j],ls=PATTERNS[j],
                                       lw=1.1,alpha=.95,label=f"{labels[j]}  {auc[j]:.4f}",zorder=3)
            right.legend(handles=[handles[j] for j in range(n)],loc="lower right",
                         ncol=2,fontsize=7.1,handlelength=2.2,columnspacing=.8,
                         labelspacing=.24,borderpad=.42,framealpha=.96,edgecolor=".85",
                         title="SNOMED code · AUROC",title_fontsize=7.6)
        fig.subplots_adjust(left=.075,right=.985,bottom=.07,top=.96,hspace=.41,wspace=.25)
        # Keep distinct fixed page layouts; first page uses the historical stem.
        suffix="" if start==0 else f"_part{start//3+1}"
        for ext in ("pdf","png"):
            fig.savefig(out/f"{stem}{suffix}.{ext}",dpi=300,bbox_inches="tight",pad_inches=.05)
        plt.close(fig)
