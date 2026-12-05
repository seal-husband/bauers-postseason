import pandas as pd, numpy as np
SW = ['foul','foul_tip','swinging_strike','swinging_strike_blocked','hit_into_play']
def prep(d):
    s = d[d.description.isin(SW) & d.swing_length.notna()].copy()
    return s
def X(s):
    return np.column_stack([np.ones(len(s)), s.plate_z, s.plate_z**2, s.plate_x, s.plate_x**2, s.release_speed,
                            (s.strikes==1), (s.strikes==2), s.balls]).astype(float)
names = ['const','plate_z','plate_z^2','plate_x','plate_x^2','velo','1S','2S','balls']
rs = prep(pd.read_parquet('bauers_rs2026.parquet'))
for y in ['swing_length','bat_speed']:
    Xm, yv = X(rs), rs[y].values
    b, *_ = np.linalg.lstsq(Xm, yv, rcond=None)
    r = yv - Xm @ b; s2 = r @ r / (len(yv) - len(b)); se = np.sqrt(np.diag(s2 * np.linalg.inv(Xm.T @ Xm)))
    print(f'--- {y}  R2={1 - r.var()/yv.var():.3f}')
    for n, bb, ee in zip(names, b, se): print(f'  {n:10s} {bb:8.3f} ± {ee:.3f}  t={bb/ee:6.2f}')
    if y == 'swing_length': bL = b
    else: bS = b
ps = prep(pd.read_parquet('bauers_postseason_2026.parquet')).sort_values(['game_date','game_pk','at_bat_number','pitch_number'])
ps['len_pred'] = X(ps) @ bL; ps['len_resid'] = ps.swing_length - ps.len_pred
ps['bs_pred'] = X(ps) @ bS; ps['bs_resid'] = ps.bat_speed - ps.bs_pred
sel = ps[ps.game_date.isin(['2026-10-12','2026-10-14']) & ps.pitcher.isin(ps[ps.events.isin(['walk','home_run']) & ps.game_date.isin(['2026-10-12','2026-10-14'])].pitcher)]
sel = sel[sel.at_bat_number.isin(ps[ps.events.isin(['walk','home_run']) & ps.game_date.isin(['2026-10-12','2026-10-14'])].at_bat_number)]
print(sel[['game_date','pitch_number','balls','strikes','pitch_type','release_speed','plate_x','plate_z','swing_length','len_pred','len_resid','bat_speed','bs_pred','bs_resid']].round(2).to_string(index=False))
print('RS resid sd len', round(np.std(rs.swing_length - X(rs)@bL),2), 'bs', round(np.std(rs.bat_speed - X(rs)@bS),2))
print('PS all swings mean resid len', round(ps.len_resid.mean(),3), 'bs', round(ps.bs_resid.mean(),3), 'n', len(ps))
print('====')
allp = pd.read_parquet('bauers_postseason_2026.parquet')
keys = allp[allp.pitch_number >= 11][['game_pk','at_bat_number']].drop_duplicates()
print(keys.merge(allp[['game_pk','at_bat_number','game_date','pitcher']].drop_duplicates(), how='left'))
k = ps.merge(keys)
print(k[['game_date','pitch_number','strikes','pitch_type','release_speed','plate_x','plate_z','swing_length','len_pred','len_resid','bat_speed','bs_pred','bs_resid']].round(2).to_string(index=False))
