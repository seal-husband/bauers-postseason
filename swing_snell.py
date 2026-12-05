import pandas as pd
pd.set_option('display.width', 250)
SW = ['foul','foul_tip','swinging_strike','swinging_strike_blocked','hit_into_play','foul_bunt','missed_bunt']
rs = pd.read_parquet('bauers_rs2026.parquet'); ps = pd.read_parquet('bauers_postseason_2026.parquet')
s_rs = rs[rs.description.isin(SW) & rs.bat_speed.notna()]; s2 = s_rs[s_rs.strikes == 2]
pa = ps[(ps.game_date == '2026-10-14') & (ps.events == 'home_run')][['game_pk','at_bat_number']].iloc[0]
pa = ps[(ps.game_pk == pa.game_pk) & (ps.at_bat_number == pa.at_bat_number)].sort_values('pitch_number')
c = ['pitch_number','balls','strikes','pitch_type','release_speed','zone','plate_x','plate_z','description','launch_speed','launch_angle','bat_speed','swing_length','attack_angle','attack_direction','intercept_ball_minus_batter_pos_x_inches','intercept_ball_minus_batter_pos_y_inches','hit_distance_sc','hc_x','hc_y']
print(pa[c].round(2).to_string(index=False))
sw = pa[pa.description.isin(SW)]
print('mean bat/len', sw.bat_speed.mean().round(1), sw.swing_length.mean().round(2), 'fouls only', sw[sw.description!='hit_into_play'][['bat_speed','swing_length']].mean().round(2).to_dict())
for _, r in sw.iterrows():
    print(r.pitch_number, r.pitch_type, r.bat_speed, 'RS pct', round((s_rs.bat_speed < r.bat_speed).mean()*100), '2S pct', round((s2.bat_speed < r.bat_speed).mean()*100), 'len pct', round((s_rs.swing_length < r.swing_length).mean()*100))
hr = rs[rs.events == 'home_run']
print('RS HR n', len(hr), hr[['bat_speed','swing_length','launch_speed','launch_angle','intercept_ball_minus_batter_pos_y_inches']].mean().round(1).to_dict())
print('RS hardest in-play bat speed top', s_rs.bat_speed.nlargest(5).tolist())
ev = ps[ps.launch_speed.notna()]; print('PS max EV', ev.launch_speed.max(), 'PS max bat', ps.bat_speed.max())
