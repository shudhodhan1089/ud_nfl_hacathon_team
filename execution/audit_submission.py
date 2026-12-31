"""Read-only verification of T2-02 through T2-04."""
import json
from itertools import combinations
import numpy as np
import pandas as pd
from scipy import stats
from execution.final_analysis import SUMMARY as S, P, associations, improvement
from execution.speed_translation import summarize, compare
from execution.game_windows import FAMILY, KEY


def check(actual,expected):
    np.testing.assert_allclose(actual,expected,atol=1e-10,rtol=1e-8)


def audit():
    ref = pd.read_parquet(S/'translation_reference.parquet')
    r = pd.read_parquet(S/'translation_routes.parquet')
    q = pd.read_csv(S/'translation_players.csv',index_col=0)
    pred = pd.read_parquet(S.parent/'predictions/oof_predictions.parquet')
    meta = json.loads((S/'speed_translation.json').read_text())
    assert not r.duplicated(KEY).any() and r.route_ran.map(FAMILY).eq(r.family).all()
    assert ref.draft_year.value_counts().sort_index().tolist()==[21,20,16]
    assert ref.targets.sum()==2572 and ref.routes.sum()==len(r)==14579
    assert r.reason.value_counts().to_dict()==meta['reasons']
    v = r[r.reason.eq('valid')]
    assert len(v)==12712 and v.sep.isna().sum()==65 and r.sep.count()==12724
    assert v[v.sep.isna()].family.value_counts().to_dict()==dict(vertical=28,breaking=27,short=10)
    assert len(q)==57 and q.index.equals(ref.index)
    game = summarize(v)
    check(game.p90,q.p90)
    check(game.p90/ref[P],q.ratio)
    check(q.ratio.median(),.6273317223530874)
    assert q.ratio.gt(1).sum()==0
    a = ref.join(pred.query("scenario=='primary'").set_index("player_id")[["residual"]])
    actual = associations(a)
    pd.testing.assert_frame_equal(actual,pd.read_csv(S/'statistical_results.csv'),atol=1e-10)
    for z in pd.read_csv(S/'robustness_results.csv').itertuples():
        f = pred[pred.scenario.eq(z.scenario)]
        assert len(f)==z.n and f.player_id.is_unique
        y = f[z.outcome].to_numpy()
        m,n = [f[z.outcome+k].to_numpy() for k in ['_M1','_M3']]
        check([abs(y-m).mean(),abs(y-n).mean()],[z.M1,z.M3])
        for k,val in improvement(y,m,n).items():
            check(val,getattr(z,k))
    for k,val in improvement(q.p90.to_numpy(),q.traditional.to_numpy(),q.combined.to_numpy()).items():
        check(val,meta['gain'][k])
    rows = []
    for x in ['forty','combine']:
        rows.extend(compare(q,'overall',x,'p90'))
    groups = {}
    for name,g in v.dropna(subset=['sep']).groupby('family'):
        f = summarize(g).join(ref[P].rename('combine'))
        assert len(f)==57 and f.n.min()>=5
        groups[name] = f
        for x,y in combinations(['combine','p90','sep'],2):
            rows.extend(compare(f,name,x,y))
    for i,j in combinations(groups,2):
        z = groups[i].join(groups[j][['p90','n']],rsuffix='_b')
        z['n'] += z.n_b
        rows.extend(compare(z,i+' minus '+j,'combine','p90','p90_b'))
    b = pd.DataFrame(rows)
    b['q'] = stats.false_discovery_control(b.p)
    pd.testing.assert_frame_equal(b,pd.read_csv(S/'route_specific_results.csv'),atol=1e-10)
    pd.testing.assert_frame_equal(b,pd.DataFrame(meta['tests']),atol=1e-10)
    for frame,col in [(actual,'p_bh'),(b,'q')]:
        s = frame.sort_values('p')
        raw = s.p.to_numpy()*len(s)/np.arange(1,len(s)+1)
        check(np.minimum.accumulate(raw[::-1])[::-1],s[col])
    print('Verified route counts, ratios, 52 tests, 16 performance comparisons and game gain.')


if __name__=='__main__':
    audit()
