import pandas as pd, glob
fr = [pd.read_parquet(f) for f in sorted(glob.glob('rs_daily/*.parquet'))]
rs = pd.concat([f for f in fr if len(f)], ignore_index=True); rs = rs[rs.game_type == 'R']
SW = ['foul','foul_tip','swinging_strike','swinging_strike_blocked','hit_into_play']
s = rs[rs.description.isin(SW) & rs.bat_speed.notna()].copy(); s['count'] = s.balls.astype(str)+'-'+s.strikes.astype(str)
allsw = lambda d: d.groupby('count').agg(bs=('bat_speed','mean'), n=('bat_speed','size'))
A = {'lg': allsw(s), 'JB': allsw(s[s.batter==641343]), 'JC': allsw(s[s.batter==694192])}
b = pd.read_csv('bat_speed_by_count.csv').set_index('count'); c = pd.read_csv('chourio_bat_speed_by_count.csv').set_index('count')
order = ['3-0','2-0','3-1','1-0','2-1','0-0','1-1','3-2','0-1','2-2','1-2','0-2']
t = pd.DataFrame(index=order)
t['リーグ_本気'] = b.lg_bs; t['Bauers_本気'] = b.jb_bs; t['Chourio_本気'] = c.p_bs
t['リーグ_全'] = A['lg'].bs; t['Bauers_全'] = A['JB'].bs; t['Chourio_全'] = A['JC'].bs
t['n_リーグ'] = A['lg'].n; t['n_Bauers'] = A['JB'].n; t['n_Chourio'] = A['JC'].n
t.index.name = 'count'
def sub(mask):
    out = {}
    for k, d, col in [('リーグ', s, None), ('Bauers', s[s.batter==641343], None), ('Chourio', s[s.batter==694192], None)]:
        out[k+'_全'] = d[mask(d)].bat_speed.mean()
    return out
print(t.round(1).to_string())
for lab, m in [('0S', lambda d: d.strikes==0), ('1S', lambda d: d.strikes==1), ('2S', lambda d: d.strikes==2), ('全体', lambda d: d.strikes>=0)]:
    print(lab, {k: round(v,1) for k, v in sub(m).items()})
t.round(2).to_csv('bat_speed_by_count_3way.csv', encoding='utf-8-sig')
