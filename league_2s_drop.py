import pandas as pd, numpy as np, glob
fr = []
for fn in glob.glob('bycount/c*.csv'):
    d = pd.read_csv(fn, encoding='utf-8-sig'); d['S'] = int(fn[-5])
    d['avg_bat_speed'] = pd.to_numeric(d.avg_bat_speed); d = d[d.swings_competitive > 0]
    d['all_sw'] = d.swings_competitive / d.percent_swings_competitive; fr.append(d)
d = pd.concat(fr); d['bsw'] = d.avg_bat_speed * d.swings_competitive
g = d[d.S != 1].groupby(['id','name','S']).agg(comp=('swings_competitive','sum'), allsw=('all_sw','sum'), bsw=('bsw','sum')).reset_index()
g['bs'] = g.bsw / g.comp; g['cr'] = g.comp / g.allsw
w = g.pivot_table(index=['id','name'], columns='S', values=['bs','cr','comp','allsw'])
w.columns = [f'{a}{b}' for a, b in w.columns]; w = w.reset_index()
w = w[(w.allsw0 >= 150) & (w.allsw2 >= 150)].copy()
w['d_bs'] = w.bs2 - w.bs0; w['d_cr'] = w.cr2 - w.cr0
# effective all-swing drop proxy: treat non-competitive swings as unknown -> report both
print('n batters', len(w), ' league median d_bs', round(w.d_bs.median(),2), ' median d_cr', round(w.d_cr.median(),3))
for pid in (641343, 694192):
    r = w[w.id == pid].iloc[0]
    print(r['name'], f"bs0 {r.bs0:.2f} bs2 {r.bs2:.2f} d_bs {r.d_bs:+.2f} rank(least drop) {int((w.d_bs > r.d_bs).sum()+1)}/{len(w)} | cr0 {r.cr0:.3f} cr2 {r.cr2:.3f} d_cr {r.d_cr:+.3f} rank {int((w.d_cr > r.d_cr).sum()+1)}/{len(w)} | n0 {r.allsw0:.0f} n2 {r.allsw2:.0f}")
print(w.sort_values('d_bs', ascending=False).head(10)[['name','bs0','bs2','d_bs','cr0','cr2','d_cr','allsw2']].round(3).to_string(index=False))
# noise check: SE of d_bs approx sd~6/sqrt(n)
print('approx SE of d_bs for Bauers ~', round(np.sqrt(6**2/w[w.id==641343].comp0.iloc[0] + 6**2/w[w.id==641343].comp2.iloc[0]),2))
print('corr d_bs with bs0', round(w[['d_bs','bs0']].corr().iloc[0,1],3))
w.to_csv('league_2s_drop.csv', index=False, encoding='utf-8-sig')
