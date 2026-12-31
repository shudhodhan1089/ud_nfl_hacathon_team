"""Assemble standalone notebook from frozen analysis functions."""
from pathlib import Path

def part(path, start, stop=None):
    s = Path(path+'.py').read_text(encoding='utf-8-sig')
    i = s.index(start)
    return s[i:s.index(stop,i) if stop else None].strip()

fa = 'execution/final_analysis'
st = 'execution/speed_translation'
cells = [
'''# Beyond the Stopwatch: When Does Combine Speed Translate to NFL Performance?

Run all cells with the original 2027 competition CSVs attached. This notebook uses no external modules from the project. The registered prediction comparison asks whether sensor speed adds to conventional testing. Route differences are exploratory. Only aggregate summaries and eight figures are emitted.''',
part(fa,'import json','from execution.analyze')+'''
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import Image, display
from scipy import stats
roots = [Path("nfl-big-data-bowl-2027"), Path("../nfl-big-data-bowl-2027")]
roots.extend(p.parent for p in Path("/kaggle/input").rglob("game_tracking_2023.csv"))
raw = next(p for p in roots if (p/"combine_results.csv").exists())
figdir = Path("submission/figures") if Path("submission").exists() else Path("figures")
figdir.mkdir(parents=True, exist_ok=True)
CORE = ["combine_height","combine_weight","forty","ten_yd_split"]
'''+part(fa,'P = "p90','ROOT =')+'\n'+part(fa,'def draws','def matches')+'\n'+part(fa,'def evaluate','def main'),
'# 1 · Recover the forty attempts\nApply the original contiguous-segment checks and smoothing. Calculate absolute agreement between first and second valid attempts.',
part('src/kinematics','from dataclasses')+'\n'+part('execution/audit_feature_reliability','def icc','def agreement'),
'''wr = pd.read_csv(raw/"combine_results.csv").query("combine_position == 'WR'").set_index("nfl_id").sort_index()
c = pd.read_csv(raw/"combine_tracking.csv",low_memory=False,float_precision="round_trip")
c = c[c.nfl_id.isin(wr.index) & c.entity_type.eq("PLAYER") & c.drill_name.eq("FORTY_YARD_DASH")]
features = ["p90_speed_yd_s","peak_speed_yd_s","raw_peak_speed_yd_s","burst_accel_p80_yd_s2"]
records = []
for key,g in c.groupby(["draft_year","event_id","nfl_id","drill_type","drill_name","attempt"]):
    t = pd.to_datetime(g.time,format="ISO8601").astype("datetime64[ns]").astype("int64").to_numpy()/1e9
    a = extract_attempt_kinematics(t,*(g[k].to_numpy(float) for k in ["x","y","s","dir"]))
    if a["valid_attempt"]:
        records.append([key[2],t.min()]+[a[k] for k in features])
attempts = pd.DataFrame(records, columns=["id","start"]+features).sort_values(["id","start"])
wr[P] = attempts.groupby("id")[features[0]].median()
pairs = attempts[attempts.id.duplicated(False)]
rel = []
for feature in features:
    z = pairs[feature].to_numpy().reshape(-1,2)
    rel.append([icc(z).item(),*interval(icc(z[draws(len(z))]))])
assert len(z)==82 and len(attempts)==176
print("ICC and 95% intervals in feature order",np.round(rel,3))''',
'# 2 · Rebuild the cohort and predict rookie outcomes\nEach test player is excluded from scaling and training. No game feature enters a pre-draft design matrix.',
part('execution/game_windows','KEY =','def windows')+'''
cols = KEY+" team_abbr possession_team play_nullified_by_penalty pass_result route_ran separation_at_pass_forward target play_direction".split()
p = pd.read_csv(raw/"player_play.csv",usecols=cols,low_memory=False)
p = p.merge(pd.read_csv(raw/"games.csv"),on="game_id",validate="m:1")
p = p[p.season_type.eq("REG") & p.season.eq(p.nfl_id.map(wr.draft_year))]
linked = wr[wr.index.isin(p.nfl_id)]
p = p[p.play_nullified_by_penalty.eq("N") & p.team_abbr.eq(p.possession_team)
      & p.route_ran.isin(FAMILY) & p.pass_result.isin("C I IN S R COMPLETE INCOMPLETE INTERCEPTION SACK SCRAMBLE".split())].copy()
p["t"] = p.target.astype(str).str.lower().map({"true":1,"false":0,"1":1,"0":0})
assert p.t.notna().all() and not p.duplicated(KEY).any()
p["sep"] = pd.to_numeric(p.separation_at_pass_forward,errors="coerce")
base = linked.join(p.groupby("nfl_id").agg(routes=("t","size"),target_rate=("t","mean"),separation=("sep","mean")))
base = base[base.routes>=50]
complete = base.dropna(subset=CORE)
ref = complete.dropna(subset=[P]).copy()
counts = list(map(len,[wr,linked,base,complete,ref]))
print(counts)
assert counts==[107,80,63,58,57]
r = p.loc[p.nfl_id.isin(ref.index),KEY+["season","route_ran","sep","play_direction"]].reset_index(drop=True)
r["family"] = r.route_ran.map(FAMILY)
assert len(r)==14579 and r.sep.count()==12724
ref["residual"] = ref[P]-predict(ref[CORE].to_numpy(float),ref[P].to_numpy(float),1,list(LeaveOneOut().split(ref)))
assoc = associations(ref)
_,primary,comparisons = evaluate(ref,"primary")
print(pd.DataFrame(comparisons)[["outcome","M1","M3","percent","percent_low","percent_high"]])''',
'# 3 · Reconstruct movement\nRead annual partitions in chunks. Exclude failed windows before summarizing each receiver. Select illustrative paths by route label and proximity to the median duration, without separation or target information.',
part('execution/game_windows','def windows','def extract'),
'''parts, tracks = [], []
for year in range(2023,2026):
    keys = r.loc[r.season.eq(year),KEY].rename_axis("rid").reset_index()
    chunks = pd.read_csv(raw/f"game_tracking_{year}.csv",chunksize=200000,usecols=KEY+["time","s","x","y","event"])
    f = pd.concat([c[c.nfl_id.isin(ref.index)].merge(keys,on=KEY,validate="m:1") for c in chunks],ignore_index=True)
    parts.append(windows(f))
    tracks.append(f[["rid","time","x","y"]])
    print(year,len(f))
r = r.join(pd.concat(parts,verify_integrity=True))
r["reason"] = r.reason.fillna("no_tracking")
r.loc[r.unit_error.gt(1),"reason"] = "speed_disagreement"
v = r[r.reason.eq("valid")]
assert len(v)==12712 and v.sep.count()==12647
print(r.reason.value_counts(),v.groupby("family").sep.agg(["size","count"]))
tracks = pd.concat(tracks,ignore_index=True)
paths = {}
for label in ["GO","OUT","HITCH"]:
    subset = v[v.route_ran.eq(label)].sort_values(KEY)
    rid = (subset.duration-subset.duration.median()).abs().idxmin()
    g = tracks[tracks.rid.eq(rid)].sort_values("time")
    ms = pd.to_datetime(g.time,format="ISO8601").astype("int64")//1000000
    row = v.loc[rid]
    xy = g.loc[ms.between(row.snap_ms,row.throw_ms),["x","y"]].to_numpy()
    assert len(xy)==row.frames
    paths[label] = (xy-xy[0])*(1 if row.play_direction=="right" else -1)
del tracks,f''',
'# 4 · Compare route families\nUse complete throws within each family. Pair the same receivers across families for differences. Adjust all 28 tests together.',
part(st,'MEASURES =','def main')+'\n'+part(st,'    d = ref[CORE','    results.to_csv').replace("'pair',","").replace("\n    ","\n")+'\n'+part(st,'    folds = list','    d.to_csv').replace("\n    ","\n")+'''
print(results.round(4).to_string(index=False))
print("Utilization",d.ratio.median(),"Game MAE gain",gain)'''
]
