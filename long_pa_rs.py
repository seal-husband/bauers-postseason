import pandas as pd, glob
from pybaseball import playerid_reverse_lookup
pd.set_option('display.width', 250)
rs = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob('rs_daily/*.parquet')) if pd.read_parquet(f).shape[0]], ignore_index=True)
rs = rs[rs.game_type == 'R']
ps = pd.read_parquet('all_postseason_2026.parquet')[rs.columns]
def pas(d):
    p = d.groupby(['game_pk','at_bat_number']).agg(date=('game_date','first'), gt=('game_type','first'), home=('home_team','first'), away=('away_team','first'),
        top=('inning_topbot','first'), batter=('batter','first'), pitcher=('pitcher','first'), n=('pitch_number','max'), rows=('pitch_number','size'),
        ev=('events', lambda s: s.dropna().iloc[-1] if s.notna().any() else None)).reset_index()
    return p
P = pas(rs); Q = pas(ps)
print('RS PA', len(P), ' n!=rows', (P.n != P.rows).sum(), ' no event', P.ev.isna().sum())
L = P[P.n >= 10]
print(f'RS 10+ pitch PAs: {len(L)}  ({len(L)/len(P)*100:.2f}% of PA, {len(L)/P.game_pk.nunique():.2f} per game)')
print(L.n.value_counts().sort_index().to_string())
print('PS 10+:', (Q.n>=10).sum(), f'({(Q.n>=10).mean()*100:.2f}%)')
print('RS share of PAs >=10 by event:', L.ev.value_counts().to_dict())
print('RS mean pitches/PA', round(P.n.mean(),3), ' PS', round(Q.n.mean(),3))
print('longest RS PAs:'); 
ids = pd.unique(pd.concat([L.batter, L.pitcher]))
nm = playerid_reverse_lookup(ids.tolist(), key_type='mlbam'); nm = dict(zip(nm.key_mlbam, nm.name_first.str.title()+' '+nm.name_last.str.title()))
L = L.assign(batter_name=L.batter.map(nm), pitcher_name=L.pitcher.map(nm))
print(L.sort_values('n', ascending=False).head(8)[['date','batter_name','pitcher_name','n','ev']].to_string(index=False))
print('batters with most 10+:', L.batter_name.value_counts().head(6).to_dict())
print('Bauers RS 10+:', L[L.batter==641343][['date','pitcher_name','n','ev']].to_string(index=False))
tot = P.groupby('pitcher').size()
for pid, name in [(808967,'Yamamoto'),(605483,'Snell')]:
    for lab, D in [('RS', P), ('PS', Q)]:
        x = D[D.pitcher == pid]; y = x[x.n >= 10]
        print(f'\n== {name} {lab}: PA {len(x)}, 10+ {len(y)} ({len(y)/max(len(x),1)*100:.2f}%), pitches/PA {x.n.mean():.2f}')
        if len(y):
            y = y.assign(batter_name=y.batter.map(lambda b: nm.get(b)) )
            miss = y.batter_name.isna()
            if miss.any():
                n2 = playerid_reverse_lookup(y.batter[miss].tolist(), key_type='mlbam'); d2 = dict(zip(n2.key_mlbam, n2.name_first.str.title()+' '+n2.name_last.str.title()))
                y.loc[miss,'batter_name'] = y.batter[miss].map(d2)
            y['bat_team'] = y.apply(lambda r: r.away if r.top=='Top' else r.home, axis=1)
            print(y[['date','gt','bat_team','batter_name','n','ev']].sort_values('date').to_string(index=False))
# league pitcher distribution of 10+ rate (min 400 PA)
pr = P.groupby('pitcher').agg(PA=('n','size'), L10=('n', lambda s: (s>=10).sum()), ppa=('n','mean')); pr = pr[pr.PA >= 400]
for pid, name in [(808967,'Yamamoto'),(605483,'Snell')]:
    if pid in pr.index:
        r = pr.loc[pid]; print(name, 'RS 10+ rate rank (high=1)', int((pr.L10/pr.PA > r.L10/r.PA).sum()+1), '/', len(pr), ' pitches/PA rank', int((pr.ppa > r.ppa).sum()+1), ' league median rate', round((pr.L10/pr.PA).median()*100,2), 'median p/PA', round(pr.ppa.median(),2))
    else: print(name, 'PA<400', P[P.pitcher==pid].shape[0])
L.to_csv('rs2026_10plus_pitch_PAs.csv', index=False, encoding='utf-8-sig')
