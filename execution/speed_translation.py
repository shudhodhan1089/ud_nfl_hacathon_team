"""T2-04 analysis after python -m execution.game_windows."""
from itertools import combinations
import json
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import LeaveOneOut
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from execution.final_analysis import SUMMARY, P, CORE, draws, interval, predict, metrics, improvement

FIG = SUMMARY.parent/'figures'/'translation'
MEASURES = ['p90','peak','distance','duration','acceleration']


def summarize(r):
    g = r.groupby('nfl_id')
    return g[MEASURES].median().assign(n=g.size(), sep=g.sep.mean(),
                                      acceleration_n=g.acceleration.count())


def correlation(x, y, rank):
    if rank:
        x, y = [stats.rankdata(z, axis=-1) for z in (x,y)]
    x, y = [z-z.mean(axis=-1,keepdims=True) for z in (x,y)]
    return (x*y).sum(-1)/np.sqrt((x*x).sum(-1)*(y*y).sum(-1))


def compare(d, family, x, y, other=None):
    if len(d)<20:
        return
    idx = draws(len(d))
    a,b = d[x].to_numpy(float),d[y].to_numpy(float)
    for rank, test in enumerate([stats.pearsonr,stats.spearmanr]):
        est,p = test(a,b)
        boot = correlation(a[idx],b[idx],rank)
        if other:
            c = d[other].to_numpy(float)
            est -= test(a,c).statistic
            boot -= correlation(a[idx],c[idx],rank)
            p = (1+np.count_nonzero(abs(boot-est)>=abs(est)))/(1+len(boot))
        lo,hi = interval(boot)
        yield dict(family=family,x=x,y=y,method=['r','rho'][rank],players=len(d),
                   routes=int(d.n.sum()),estimate=est,low=lo,high=hi,p=p)


def main():
    r = pd.read_parquet(SUMMARY/'translation_windows.parquet')
    ref = pd.read_parquet(SUMMARY/'translation_reference.parquet')
    mismatch = r.unit_error.gt(1)
    r.loc[mismatch,'reason'] = 'speed_disagreement'
    r.loc[mismatch,MEASURES] = np.nan
    r.to_parquet(SUMMARY/'translation_routes.parquet',index=False)
    v = r[r.reason.eq('valid')]
    assert len(r)==14579 and not r.duplicated(['game_id','play_id','nfl_id']).any()
    assert v.unit_error.median()<.5 and np.allclose(v.frames,1+10*v.duration)
    d = ref[CORE+[P,'pair','routes']].join(summarize(v)).rename(columns={P:'combine'})
    d['ratio'] = d.p90/d['combine']
    d = d[d.n>=5].copy()
    assert d.index.is_unique and d['combine'].gt(0).all()
    rows = []
    for x in ['forty','combine']:
        rows.extend(compare(d,'overall',x,'p90'))
    families, coverage = {}, {}
    for name,g in r.groupby('family'):
        ok = g[g.reason.eq('valid')]
        obs = ok.dropna(subset=['sep'])
        z = summarize(obs).join(ref[P].rename('combine'))
        z = z[z.n>=5]
        families[name] = z
        coverage[name] = dict(eligible=len(g),players=g.nfl_id.nunique(),valid=len(ok),
            valid_players=ok.nfl_id.nunique(),observed=len(obs),used=int(z.n.sum()),
            supported=len(z),median_speed=z.p90.median())
        for x,y in combinations(['combine','p90','sep'],2):
            rows.extend(compare(z,name,x,y))
    for i,j in combinations(families,2):
        z = families[i].join(families[j][['p90','n']],how='inner',rsuffix='_b')
        z['n'] += z.n_b
        rows.extend(compare(z,i+' minus '+j,'combine','p90','p90_b'))
    results = pd.DataFrame(rows)
    results['q'] = stats.false_discovery_control(results.p)
    results.to_csv(SUMMARY/'route_specific_results.csv',index=False)
    folds = list(LeaveOneOut().split(d))
    y = d.p90.to_numpy(float)
    models = {}
    for name,cols in zip(['mean','traditional','sensor','combined'],
                         [[],CORE,['combine'],CORE+['combine']]):
        pred = predict(d[cols].to_numpy(float) if cols else None,y,1.,folds)
        d[name] = pred
        models[name] = metrics(y,pred)
    gain = improvement(y,d.traditional.to_numpy(),d.combined.to_numpy())
    d.to_csv(SUMMARY/'translation_players.csv')
    info = dict(reference=len(ref),excluded=ref.index.difference(d.index).tolist(),
        reasons=r.reason.value_counts().to_dict(),events=r[['snap','throw','duplicate','bad']].sum().to_dict(),
        by_year=pd.crosstab(r.season,r.reason).to_dict('index'),
        labels=r.route_ran.value_counts().to_dict(),families=coverage,
        valid=len(v),measurement_counts=v[MEASURES].count().to_dict(),
        median_absolute_speed_error=v.unit_error.median(),above_one=int((d.ratio>1).sum()),
        distribution=d[['n','combine','ratio']+MEASURES].describe().to_dict(),
        models=models,gain=gain,tests=results.to_dict('records'))
    (SUMMARY/'speed_translation.json').write_text(json.dumps(info,indent=2,allow_nan=False,default=float))
    print(results.round(3).to_string(index=False))
    print(models,gain,coverage)
    figures(d,results,models)


def figures(d,results,models):
    FIG.mkdir(parents=True,exist_ok=True)
    navy,teal,orange = '#183454','#01877d','#c85826'

    def panel(title):
        fig,ax = plt.subplots(figsize=(8,4.6),layout='constrained')
        ax.set_title(title,loc='left',weight='bold',color=navy,pad=15)
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='x',alpha=.18)
        ax.set_axisbelow(True)
        return ax

    def save(name):
        plt.savefig(FIG/(name+'.png'),dpi=160)
        plt.close()

    ax = panel('Combine sprint and typical route speed')
    ax.scatter(d['combine'],d.p90,color=teal,alpha=.8)
    x = np.linspace(d['combine'].min(),d['combine'].max())
    ax.plot(x,np.polyval(np.polyfit(d['combine'],d.p90,1),x),color=navy)
    ax.set(xlabel='Combine P90 (yd/s)',ylabel='Median route P90 (yd/s)')
    save('scatter')
    ax = panel('Share of Combine speed reached on a typical route')
    ax.hist(d.ratio,bins=10,color=teal,edgecolor='white')
    ax.axvline(d.ratio.median(),color=orange,label=f'Median {d.ratio.median():.1%}')
    ax.set(xlabel='Game P90 / Combine P90',ylabel='Players')
    ax.legend()
    save('utilization')
    ax = panel('Route relationships across receivers')
    for k,(name,color) in enumerate(zip(['vertical','breaking','short'],[navy,teal,orange])):
        t = results[(results.family==name)&(results.method=='r')]
        if len(t):
            ax.errorbar(t.estimate,np.arange(3)+.18*(1-k),
                xerr=[t.estimate-t.low,t.high-t.estimate],fmt='o',color=color,label=name,capsize=3)
    ax.axvline(0,color='gray',lw=1)
    ax.set(yticks=range(3),yticklabels=['Combine / game','Combine / separation','Game / separation'],
           xlabel='Pearson r with pointwise 95% player intervals',xlim=(-1,1),ylim=(-.45,2.6))
    ax.legend(ncol=3,loc='upper center',fontsize=8)
    save('families')
    ax = panel('Held-out error predicting typical route speed')
    bars = ax.barh(list(models),[m['mae'] for m in models.values()],color=['gray',navy,orange,teal])
    ax.bar_label(bars,fmt='%.4f',padding=4)
    ax.margins(x=.2)
    ax.set_xlabel('Leave-one-player-out MAE (yd/s) · lower is better')
    save('prediction')
    ax = panel('Matched forty and split times')
    t = d.dropna(subset=['pair']).sort_values(['pair','combine'])
    for k,row in enumerate(t.itertuples()):
        ax.plot([row.p90,row.combine],[k,k],color='#bbc9d2')
    ax.scatter(t.p90,range(len(t)),color=teal,label='Game')
    ax.scatter(t['combine'],range(len(t)),color=navy,label='Combine')
    ax.set(yticks=range(len(t)),yticklabels=[f'Pair {int(x.pair)}   ·   {x.Index}' for x in t.itertuples()],
           xlabel='Median P90 (yd/s)',ylim=(-.5,len(t)))
    ax.legend(ncol=2,loc='upper center')
    save('matches')


if __name__ == '__main__':
    main()
