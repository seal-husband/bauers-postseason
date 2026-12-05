import pandas as pd, numpy as np, glob
from scipy import stats
pd.set_option('display.width', 250)
fr = [pd.read_parquet(f) for f in sorted(glob.glob('rs_daily/*.parquet'))]
rs = pd.concat([f for f in fr if len(f)], ignore_index=True); rs = rs[rs.game_type == 'R']
ps = pd.read_parquet('all_postseason_2026.parquet')
SW = ['foul','foul_tip','swinging_strike','swinging_strike_blocked','hit_into_play']
WH = ['swinging_strike','swinging_strike_blocked','foul_tip']
def tag(d):
    d = d[~d.description.isin(['pitchout','hit_by_pitch','foul_bunt','missed_bunt','bunt_foul_tip'])].copy()
    d['cls'] = d.pitch_type.map(lambda p: 'FB' if p in ('FF','SI','FC') else 'nonFB')
    d['sw'] = d.description.isin(SW); d['wh'] = d.description.isin(WH); d['inz'] = d.zone.between(1, 9)
    d['bat_team'] = d.away_team.where(d.inning_topbot == 'Top', d.home_team); return d
rs, ps = tag(rs), tag(ps)
def prof(d):
    o, z = d[~d.inz], d[d.inz]
    return pd.Series(dict(pitches=len(d), chase=o.sw.mean(), z_swing=z.sw.mean(), whiff_per_sw=d.wh[d.sw].mean(),
        nonFB_chase=o[o.cls=='nonFB'].sw.mean(), nonFB_whiff=d[(d.cls=='nonFB') & d.sw].wh.mean(), n_nonFB_sw=int(((d.cls=='nonFB') & d.sw).sum()),
        FB_whiff=d[(d.cls=='FB') & d.sw].wh.mean()))
def ptest(k, n, p0): return stats.binomtest(int(round(k)), int(n), p0).pvalue if n else np.nan
for pid, nm in [(808967,'Yamamoto'),(605483,'Snell')]:
    base = prof(rs[rs.pitcher == pid])
    vsM = ps[(ps.pitcher == pid) & (ps.bat_team == 'MIL')]; vsO = ps[(ps.pitcher == pid) & (ps.bat_team != 'MIL')]
    t = pd.DataFrame({'RS all opp': base, 'PS vs MIL': prof(vsM), 'PS vs others': prof(vsO)})
    print(f'\n===== {nm}  (MIL games: {sorted(vsM.game_date.dt.strftime("%m-%d").unique())}, others: {sorted(vsO.bat_team.unique())})'); print(t.round(3).to_string())
    o = vsM[~vsM.inz]; n = len(o); print('  chase vs MIL p=%.3f (n=%d)' % (ptest(o.sw.sum(), n, base.chase), n))
    s = vsM[vsM.sw]; print('  whiff/sw vs MIL p=%.3f (n=%d)' % (ptest(s.wh.sum(), len(s), base.whiff_per_sw), len(s)))
# Brewers team: PS home vs away vs RS
m_rs, m_ps = rs[rs.bat_team == 'MIL'], ps[ps.bat_team == 'MIL']
m_ps = m_ps.assign(home=m_ps.home_team == 'MIL')
print('\n===== MIL hitters'); print(pd.DataFrame({'RS': prof(m_rs), 'PS home': prof(m_ps[m_ps.home]), 'PS away': prof(m_ps[~m_ps.home])}).round(3).to_string())
m_rs2 = m_rs.assign(home=m_rs.home_team == 'MIL'); print(pd.DataFrame({'RS home': prof(m_rs2[m_rs2.home]), 'RS away': prof(m_rs2[~m_rs2.home])}).round(3).to_string())
# Bauers: decisions and timing by pitch class
br = tag(pd.read_parquet('bauers_rs2026.parquet')); bp = ps[ps.batter == 641343]
print('\n===== Bauers'); print(pd.DataFrame({'RS': prof(br), 'PS': prof(bp)}).round(3).to_string())
bpf = tag(pd.read_parquet('bauers_postseason_2026.parquet'))
for lab, d in [('RS', br), ('PS', bpf)]:
    c = d[d.sw & d.intercept_ball_minus_batter_pos_y_inches.notna()]
    print(lab, 'contact depth by class', c.groupby('cls').intercept_ball_minus_batter_pos_y_inches.agg(['mean','std','size']).round(1).to_dict('index'))
