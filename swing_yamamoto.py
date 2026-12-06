import os, pandas as pd, numpy as np
pd.set_option('display.width', 250)
if os.path.exists('bauers_rs2026.parquet'):    # from_statcast_data.py, or an earlier run of this script
    rs = pd.read_parquet('bauers_rs2026.parquet')
else:
    from pybaseball import statcast_batter
    rs = statcast_batter('2026-03-20', '2026-09-28', player_id=641343)
    rs = rs[rs.game_type == 'R']; rs.to_parquet('bauers_rs2026.parquet', index=False)
ps = pd.read_parquet('bauers_postseason_2026.parquet')
SW = ['foul','foul_tip','swinging_strike','swinging_strike_blocked','hit_into_play','foul_bunt','missed_bunt']
cols = ['bat_speed','swing_length','attack_angle','attack_direction','swing_path_tilt','intercept_ball_minus_batter_pos_x_inches','intercept_ball_minus_batter_pos_y_inches']
def swings(d): return d[d.description.isin(SW) & d.bat_speed.notna()].copy()
def comp(d): return d[(d.bat_speed >= 60) | ((d.bat_speed >= 50) & (d.launch_speed >= 90))]
ps = ps.sort_values(['game_date','game_pk','at_bat_number','pitch_number'])
y = ps[(ps.game_date == '2026-10-12') & (ps.pitch_number == 12)]
key = y[['game_pk','at_bat_number']].iloc[0]
pa = ps[(ps.game_pk == key.game_pk) & (ps.at_bat_number == key.at_bat_number)]
print('=== 山本 12球 ===')
print(pa[['pitch_number','balls','strikes','pitch_type','release_speed','zone','description','launch_speed','launch_angle','hit_location','bb_type']+cols].round(1).to_string(index=False))
print('swings with bat tracking in PA:', pa.description.isin(SW).sum(), pa.bat_speed.notna().sum())
for name, d in [('RS', rs), ('PS', ps)]:
    s = swings(d); c = comp(s)
    print(f'\n=== {name}: swings {len(s)}, competitive {len(c)} ===')
    print('all swings', s[cols].describe().loc[['mean','50%','std','min','max']].round(1).to_string())
    print('competitive mean', c[cols].mean().round(1).to_dict())
    s2 = s[s.strikes == 2]
    print('2-strike swings', len(s2), s2[cols[:3]].mean().round(1).to_dict(), ' <2:', s[s.strikes < 2][cols[:3]].mean().round(1).to_dict())
    for k, g in s.groupby(s.description.replace({'foul_tip':'foul','swinging_strike_blocked':'swinging_strike'})):
        print(f'  {k:16s} n={len(g):4d}', g[cols].mean().round(1).to_dict())
    # 2-strike foul percentile of yamamoto swings
s_rs = swings(rs)
f2 = s_rs[(s_rs.strikes == 2)]
for _, r in pa[pa.description.isin(SW)].iterrows():
    print(r.pitch_number, r.pitch_type, r.bat_speed, 'pctile in RS all swings', round((s_rs.bat_speed < r.bat_speed).mean()*100), ' in RS 2-strike swings', round((f2.bat_speed < r.bat_speed).mean()*100))
