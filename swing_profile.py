"""打者のスイング速度/長さのカウント依存と、コース・球速で調整した残差 (usage: swing_profile.py <mlbam_id> <tag>)"""
import sys, glob, os, pandas as pd, numpy as np
from scipy import stats
from pybaseball import statcast_batter
pid, tag = int(sys.argv[1]), sys.argv[2]
pd.set_option('display.width', 250)
SW = ['foul','foul_tip','swinging_strike','swinging_strike_blocked','hit_into_play']
f = f'{tag}_rs2026.parquet'
if not os.path.exists(f):
    r = statcast_batter('2026-03-20', '2026-09-28', player_id=pid); r[r.game_type == 'R'].to_parquet(f, index=False)
rs = pd.read_parquet(f); rs = rs[rs.description.isin(SW) & rs.swing_length.notna() & rs.bat_speed.notna()].copy()
# 1) season vs league
lb = pd.read_csv('savant_battracking_2026.csv', encoding='utf-8-sig')
for c in ['avg_bat_speed','swing_length']: lb[c] = pd.to_numeric(lb[c])
q = lb[lb.swings_competitive >= 500]; me = lb[lb.id == pid].iloc[0]
print(f'== season: comp swings {me.swings_competitive}')
for c in ['avg_bat_speed','swing_length','hard_swing_rate','squared_up_per_bat_contact','blast_per_swing','whiff_per_swing']:
    print(f'  {c:28s} {me[c]:.3f}  lg wmean {np.average(q[c], weights=q.swings_competitive):.3f}  rank {int((q[c]>me[c]).sum()+1)}/{len(q)}')
# 2) by count from leaderboards
rows = []
for fn in sorted(glob.glob('bycount/c*.csv')):
    d = pd.read_csv(fn, encoding='utf-8-sig'); d = d[d.swings_competitive > 0]
    for c in ['avg_bat_speed','swing_length']: d[c] = pd.to_numeric(d[c])
    d['all_sw'] = d.swings_competitive / d.percent_swings_competitive
    m = d[d.id == pid]; w = d.swings_competitive
    rows.append(dict(count=fn[-6]+'-'+fn[-5], S=int(fn[-5]), lg_bs=np.average(d.avg_bat_speed, weights=w), lg_len=np.average(d.swing_length, weights=w),
        lg_comp=w.sum()/d.all_sw.sum(), lg_n=d.all_sw.sum(),
        p_bs=m.avg_bat_speed.iloc[0] if len(m) else np.nan, p_len=m.swing_length.iloc[0] if len(m) else np.nan,
        p_comp=m.percent_swings_competitive.iloc[0] if len(m) else np.nan, p_n=m.all_sw.iloc[0] if len(m) else 0))
t = pd.DataFrame(rows); t['diff'] = t.p_bs - t.lg_bs
print(t.drop(columns='S').round(3).to_string(index=False))
t.to_csv(f'{tag}_bat_speed_by_count.csv', index=False, encoding='utf-8-sig')
for k, g in t[t.p_n > 0].groupby('S'):
    print(f'  {k}S  lg bs {np.average(g.lg_bs, weights=g.lg_n):.2f} len {np.average(g.lg_len, weights=g.lg_n):.3f} comp {np.average(g.lg_comp, weights=g.lg_n):.3f} | '
          f'P bs {np.average(g.p_bs, weights=g.p_n):.2f} len {np.average(g.p_len, weights=g.p_n):.3f} comp {np.average(g.p_comp, weights=g.p_n):.3f}')
print(rs.groupby('strikes').agg(n=('bat_speed','size'), bs=('bat_speed','mean'), len=('swing_length','mean'), slow65=('bat_speed', lambda x:(x<65).mean()), short7=('swing_length', lambda x:(x<7).mean())).round(3))
print('  <2S vs 2S  bs p=%.4f  len p=%.4f' % (stats.mannwhitneyu(rs[rs.strikes<2].bat_speed, rs[rs.strikes==2].bat_speed).pvalue, stats.mannwhitneyu(rs[rs.strikes<2].swing_length, rs[rs.strikes==2].swing_length).pvalue))
# 3) regression
def X(s): return np.column_stack([np.ones(len(s)), s.plate_z, s.plate_z**2, s.plate_x, s.plate_x**2, s.release_speed, s.strikes==1, s.strikes==2, s.balls]).astype(float)
names = ['const','plate_z','plate_z^2','plate_x','plate_x^2','velo','1S','2S','balls']; B = {}
for y in ['swing_length','bat_speed']:
    Xm, yv = X(rs), rs[y].values; b, *_ = np.linalg.lstsq(Xm, yv, rcond=None); r = yv - Xm@b
    se = np.sqrt(np.diag(r@r/(len(yv)-len(b)) * np.linalg.inv(Xm.T@Xm))); B[y] = b
    print(f'-- {y} R2={1-r.var()/yv.var():.3f} resid sd {r.std():.2f}  ' + '  '.join(f'{n}={bb:.3f}(t={bb/e:.1f})' for n, bb, e in zip(names, b, se) if n in ('velo','1S','2S','balls','plate_z')))
# 4) postseason residuals
ps = pd.read_parquet('all_postseason_2026.parquet'); ps = ps[(ps.batter == pid) & ps.description.isin(SW) & ps.swing_length.notna()].copy()
ps['len_res'] = ps.swing_length - X(ps)@B['swing_length']; ps['bs_res'] = ps.bat_speed - X(ps)@B['bat_speed']
print(f'== PS swings {len(ps)}: mean resid len {ps.len_res.mean():+.3f}  bs {ps.bs_res.mean():+.3f}')
allp = pd.read_parquet('all_postseason_2026.parquet'); allp = allp[allp.batter == pid]
L = allp.groupby(['game_pk','at_bat_number']).pitch_number.max(); L = L[L >= 10].reset_index()[['game_pk','at_bat_number']]
k = ps.merge(L).sort_values(['game_date','at_bat_number','pitch_number'])
print(k[['game_date','pitch_number','balls','strikes','pitch_type','release_speed','zone','plate_x','plate_z','description','launch_speed','launch_angle','swing_length','len_res','bat_speed','bs_res','intercept_ball_minus_batter_pos_y_inches']].round(2).to_string(index=False))
print(k.groupby('game_date')[['len_res','bs_res','bat_speed','swing_length']].mean().round(2))
for _, r in allp.merge(L).sort_values(['game_date','pitch_number']).iterrows():
    if r.pitch_number == 1: print(r.game_date, r.inning, r.inning_topbot, 'outs', r.outs_when_up, 'on', [b for b in ('on_1b','on_2b','on_3b') if pd.notna(r[b])], 'score', r.bat_score, '-', r.fld_score, 'stand', r.stand)
    if pd.notna(r.events): print('   ->', r.events, r.des[:120])
