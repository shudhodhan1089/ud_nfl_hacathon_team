"""Aggregate WR distribution panels and repeatability intervals."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator


def label(key):
    if key == "ten_yd_split":
        return "10-yard split"
    return (key.removesuffix("_median").replace("_yd_s2","").replace("_yd_s","")
            .replace("_yd","").replace("_deg","").removesuffix("_s")
            .replace("_"," ").replace("combine ","").replace("ten split","10 yd split")
            .replace("iqr","IQR").capitalize())


def figures(ref, rel, folder, baseline, sensors, outcomes, units):
    folder.mkdir(parents=True,exist_ok=True)
    ink, teal = "#143455","#00776D"
    years = sorted(ref.draft_year.unique())
    colors = ["#00776D","#C25818","#4750A0","#933E76"]
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,
                         "axes.labelcolor":ink,"axes.titlecolor":ink,"font.size":10})
    for group, fields in [("baseline",baseline),("sensor",sensors),("outcome",outcomes)]:
        keys = [k for k in fields if ref[k].count() >= 3]
        for start in range(0,len(keys),5):
            batch = keys[start:start+5]
            fig, axes = plt.subplots(len(batch),3,figsize=(14,2.65*len(batch)+1.4),squeeze=False)
            for row, k in enumerate(batch):
                a,b,c = axes[row]
                v = ref[k].dropna()
                a.hist(v,bins="auto",color=teal,edgecolor="white")
                a.set_ylabel("Players")
                a.yaxis.set_major_locator(MaxNLocator(integer=True))
                a.set_title(f"{label(k)}  ·  n={len(v)}",loc="left",fontweight="bold")
                groups = [ref.loc[ref.draft_year.eq(y),k].dropna() for y in years]
                b.boxplot(groups,patch_artist=True,boxprops={"facecolor":"#ACD8D2"},
                          medianprops={"color":ink,"linewidth":2})
                b.set_xticks(range(1,len(years)+1),[f"{y}\nn={len(s)}" for y,s in zip(years,groups)])
                b.set_ylabel(units[k])
                for i,(year,s) in enumerate(zip(years,groups)):
                    if len(s):
                        c.ecdf(s, label=str(year),color=colors[i%len(colors)],linewidth=1.8)
                c.set_ylim(0,1.05)
                c.set_ylabel("Cumulative fraction")
                c.legend(fontsize=8,frameon=False,loc="lower right")
                for ax in (a,c):
                    ax.set_xlabel(units[k])
                    ax.xaxis.set_major_locator(MaxNLocator(5))
                for ax in (a,b,c):
                    ax.grid(axis="y",alpha=.17)
                    ax.set_axisbelow(True)
            fig.suptitle(f"WR  /  {group.title()} distributions     •     ≥50 routes, core tests, forty     •     {len(ref)} players",
                         color=ink,fontsize=16,fontweight="bold",y=.985)
            fig.tight_layout(rect=(.01,.01,.99,.955),h_pad=1.6,w_pad=2.4)
            fig.savefig(folder/f"{group}_{1+start//5}.png",dpi=125)
            plt.close(fig)
    table = rel[(rel.cohort == "all_wr") & rel.icc_a1.notna()].sort_values("icc_a1")
    fig, ax = plt.subplots(figsize=(11,5.6))
    for i,r in enumerate(table.itertuples()):
        ax.plot([r.ci_low,r.ci_high],[i,i],color=teal,lw=2)
        ax.scatter(r.icc_a1,i,c=ink,zorder=3)
    ax.set_yticks(range(len(table)),[f"{label(r.feature)}  (n={int(r.pairs)})" for r in table.itertuples()])
    ax.axvline(0,color="gray",lw=1)
    ax.set_xlabel("Absolute agreement ICC(A,1)   /   95% player bootstrap interval")
    ax.set_title("Repeated forty attempts  ·  All WR pairs",fontweight="bold",fontsize=16,pad=15)
    ax.grid(axis="x",alpha=.2)
    fig.tight_layout()
    fig.savefig(folder/"agreement.png",dpi=140)
    plt.close(fig)
