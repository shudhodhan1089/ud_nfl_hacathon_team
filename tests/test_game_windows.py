import numpy as np
import pandas as pd
from execution.game_windows import windows
from execution.speed_translation import summarize, correlation, CORE


def test_windows():
    f = pd.DataFrame(dict(rid=0,time=pd.date_range('2024',periods=8,freq='100ms').astype(str),
        x=np.arange(8)*.4,y=2.,s=[12]+[4]*6+[12],
        event=['','ball_snap','','','','','pass_forward','']))
    frames = [f,f.drop(3),pd.concat([f,f.iloc[[3]]]),f.drop(6),
              f.assign(s=20),f.assign(time='bad'),f.drop(1)]
    a = windows(pd.concat([v.assign(rid=i) for i,v in enumerate(frames)],ignore_index=True))
    assert a.reason.tolist()==['valid','gap','duplicate','missing_forward','physical','timestamp','missing_snap']
    np.testing.assert_allclose(a.loc[0,['duration','distance','p90','peak','acceleration']].astype(float),
                               [.5,2,4,4,0],atol=1e-10)
    assert a.p90.count()==1


def test_equal_players_and_ranks():
    f = pd.DataFrame(dict(nfl_id=[1,1,1,2],p90=[1,2,12,4],peak=5,distance=5,
                          duration=2,acceleration=1,sep=[2,3,4,1]))
    z = summarize(f)
    assert z.p90.tolist()==[2,4] and z.sep.tolist()==[3,1]
    assert set(CORE)=={'combine_height','combine_weight','forty','ten_yd_split'}
    a = np.array([1.,2.,2.,10.])
    assert np.isclose(correlation(a,-a,True),-1)
