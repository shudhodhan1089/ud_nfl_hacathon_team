"""Publication figures for the WR analysis."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, GOLD = "#145578", "#bd501b"
LABELS = ["Target rate (%)", "Separation at throw (yd)"]
KEYS = ["target_rate", "separation"]


def plot(d, table, comparisons, oof, models):
    dest = Path("artifacts/figures/final")
    dest.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top":False, "axes.spines.right":False,
                         "font.size":11, "axes.labelcolor":"#17334a"})

    def save(fig, name, title):
        fig.suptitle(title, weight="bold", color="#17334a")
        fig.savefig(dest/(name+".png"), dpi=300, bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(6,4), layout="constrained")
    mat = table.r.to_numpy().reshape(-1,4)
    im = ax.imshow(mat, cmap="RdBu", vmin=-.6, vmax=.6, aspect="auto")
    ax.set_xticks(range(4), ["Rate\nr","Rate\nρ","Separation\nr","Separation\nρ"])
    ax.set_yticks(range(6), ["Height","Weight","Forty","10 yd split","P90","P90 residual"])
    for (i,j), v in np.ndenumerate(mat):
        ax.text(j,i,f"{v:+.2f}", ha="center", va="center",
                color="white" if abs(v)>.36 else "black")
    fig.colorbar(im, ax=ax)
    save(fig,"correlations","Player correlations  •  n = 57")

    speed = "P90 speed (yd/s)"
    p = d.p90_speed_yd_s_median
    def cloud(ax,x,y,xlab,ylab):
        ax.scatter(x,y,color=BLUE,s=34,alpha=.78,edgecolors="white",linewidth=.5)
        ax.set(xlabel=xlab, ylabel=ylab)
        ax.grid(alpha=.15)
        ax.set_axisbelow(True)

    for name,x,y,xlab,ylab,title in [
        ("forty",d.forty,p,"Forty time (s)",speed,"Timed sprint and sensor speed"),
        ("targets",p,100*d.target_rate,speed,LABELS[0],"Targets per route"),
        ("separation",p,d.separation,speed,LABELS[1],"Separation on observed throws")]:
        fig, ax = plt.subplots(figsize=(5,4),layout="constrained")
        cloud(ax,x,y,xlab,ylab)
        save(fig,name,title+"  •  n = 57")

    for kind,title in [("residuals","Speed above conventional prediction"),
                       ("performance","Held-out mean absolute error"),
                       ("predicted","Held-out predictions against observations"),
                       ("robustness","MAE reduction with sensor  •  95% paired intervals")]:
        fig, axes = plt.subplots(1,2,figsize=(10,4.4),layout="constrained")
        for ax,key,label,factor in zip(axes,KEYS,LABELS,[100,1]):
            unit = "percentage points" if factor==100 else "yards"
            if kind=="residuals":
                cloud(ax,d.residual,d[key]*factor,"P90 residual (yd/s)",label)
                ax.axvline(0,color=GOLD,ls=":")
            elif kind=="performance":
                vals = [models[key]["models"][m]["mae"]*factor for m in ("M1","M3")]
                bars = ax.bar(["Traditional","+ P90"],vals,color=[BLUE,GOLD],width=.55)
                ax.bar_label(bars,fmt="%.3f",padding=4)
                ax.set(ylim=(0,max(vals)*1.2),ylabel=unit,title=label)
            elif kind=="predicted":
                for m,color,marker in [("M1",BLUE,"o"),("M3",GOLD,"x")]:
                    ax.scatter(oof[key]*factor,oof[key+"_"+m]*factor,
                               label=m,c=color,marker=marker,alpha=.75)
                limits = ax.get_xlim()
                ax.plot(limits,limits,":",color="gray")
                ax.set(xlabel="Actual "+label,ylabel="Predicted "+label)
                ax.legend()
            else:
                block = comparisons[comparisons.outcome==key]
                ax.axvline(0,ls=":",color=GOLD)
                for i, row in enumerate(block.itertuples()):
                    ax.hlines(i,row.low*factor,row.high*factor,color=BLUE)
                    ax.scatter(row.gain*factor,i,color=GOLD,zorder=3)
                ax.set_yticks(range(len(block)),["Primary","≥20 routes","≥100 routes",
                    "WR match","Peak","Upper flag removed","α = 0.1","α = 10"])
                ax.invert_yaxis()
                ax.set(title=label,xlabel=unit+"  •  positive favors M3")
        save(fig,kind,title)
