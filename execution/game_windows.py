"""T2-04 tracking extraction. Run from project root."""
import numpy as np
from src.kinematics import smooth_speed_and_accel
import pandas as pd
from execution.consumer import verify, audit, number
from execution.final_analysis import SUMMARY, options, populations, load, matches, P

KEY = ['game_id','play_id','nfl_id']
FAMILY = {label: name for name, labels in {
    'vertical':'GO POST CORNER WHEEL', 'breaking':'CROSS IN OUT ANGLE',
    'short':'HITCH SLANT FLAT SCREEN'}.items() for label in labels.split()}


def windows(f):
    f = f.sort_values(['rid','time']).copy()
    f['ms'] = pd.to_datetime(f.time, errors='coerce', format='ISO8601').astype('int64') // 1000000
    f['snap'] = f.event.eq('ball_snap')
    f['throw'] = f.event.eq('pass_forward')
    f['bad'] = f.ms.lt(0)
    f['duplicate'] = f.duplicated(['rid','ms'])
    g = f.groupby('rid')
    a = g[['snap','throw','bad','duplicate']].sum()
    for col in ['snap','throw']:
        a[col+'_ms'] = f.ms.where(f[col]).groupby(f.rid).min()
    a['reason'] = np.select([a.bad.gt(0),a.duplicate.gt(0),a.snap.eq(0),a.throw.eq(0),
        a.snap.gt(1),a.throw.gt(1),a.throw_ms.le(a.snap_ms)],
        ['timestamp','duplicate','missing_snap','missing_forward','multiple_snap',
         'multiple_forward','order'],default='valid')
    w = f.join(a[['snap_ms','throw_ms','reason']],on='rid')
    w = w[w.reason.eq('valid') & w.ms.between(w.snap_ms,w.throw_ms)].copy()
    g = w.groupby('rid')
    w['gap'] = g.ms.diff().fillna(100).ne(100)
    w['step'] = np.hypot(g.x.diff(),g.y.diff())
    w['error'] = (w.step*10-w.s).abs()
    w['physical'] = ~(w.s.between(0,13) & w.x.between(-5,125) & w.y.between(-5,59)) | w.step.gt(1.5)
    for flag in ['physical','gap']:
        bad = g[flag].any()
        a.loc[bad[bad].index,'reason'] = flag
    w = w[w.rid.isin(a.index[a.reason.eq('valid')])]
    g = w.groupby('rid')
    w = w.copy()
    w['s'] = g.s.transform(lambda x: smooth_speed_and_accel(np.arange(len(x))*.1, x.to_numpy(float))[0])
    g = w.groupby('rid')
    b = g.agg(peak=('s','max'),distance=('step','sum'),frames=('ms','size'),
              unit_error=('error','median'))
    b['p90'] = g.s.quantile(.9)
    b['duration'] = (a.throw_ms-a.snap_ms)/1000
    acc = (w.s-g.s.transform('first'))/.5
    b['acceleration'] = acc[w.ms.eq(w.snap_ms+500)].groupby(w.rid).first().where(lambda x:x.abs()<=12)
    return a.join(b)


def extract():
    args = options()
    d = populations(load(args)[0].sort_index())['eligible_50'].copy()
    assert len(d)==57 and d.index.is_unique
    d['pair'] = matches(d[['forty','ten_yd_split',P]]).pair
    p = verify(args.raw_dir,args.processed_dir,SUMMARY,{})[2]
    audit(p)
    r = p.loc[p.route & p.nfl_id.isin(d.index),KEY+['season','route_ran','separation_at_pass_forward']].reset_index(drop=True)
    r['sep'] = number(r.pop('separation_at_pass_forward'))
    r['family'] = r.route_ran.map(FAMILY)
    assert r.family.notna().all() and not r.duplicated(KEY).any()
    np.testing.assert_array_equal(r.groupby('nfl_id').size(),d.routes)
    np.testing.assert_allclose(r.groupby('nfl_id').sep.mean(),d.separation)
    parts = []
    for year in range(2023,2026):
        keys = r.loc[r.season.eq(year),KEY].rename_axis('rid').reset_index()
        chunks = pd.read_csv(args.raw_dir/f'game_tracking_{year}.csv',chunksize=200000,
                             usecols=KEY+['time','s','x','y','event'])
        f = pd.concat([c[c.nfl_id.isin(d.index)].merge(keys,on=KEY,validate='m:1')
                       for c in chunks],ignore_index=True)
        print(year,len(f),flush=True)
        parts.append(windows(f))
    r = r.join(pd.concat(parts,verify_integrity=True))
    r['reason'] = r.reason.fillna('no_tracking')
    print(r.reason.value_counts(),r.unit_error.describe())
    r.to_parquet(SUMMARY/'translation_windows.parquet',index=False)
    d.to_parquet(SUMMARY/'translation_reference.parquet')


if __name__ == '__main__':
    extract()
