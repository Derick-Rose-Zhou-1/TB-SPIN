from bridge import *
from itertools import product,permutations
m=init();r=m.ref.values;mo=m.lineage.eq('Monocyte').values
def ec(x):
 a=np.sort(x[r]);return (np.searchsorted(a,x)+np.searchsorted(a,x,'right'))/9000
u=get(A/'02_MODEL_PERCENTILES').set_index('cell_id').loc[m.cell_id]
S=np.load('scores.npz');out=[]
def calc(tag,x,y):
 a=ec(np.median(x,axis=0))>=.95;b=ec(np.median(y,axis=0))>=.95
 out.append(dict(stage=tag,a=a.sum(),b=b.sum(),both=(a&b).sum(),mono=mo[a&b].sum(),share=mo[a&b].mean()))
old=u.filter(like='u6M').values.T;yr=u.filter(like='u12M').values.T
for keep,replace180,replace365 in product([0,1],repeat=3):
 x=old[1-keep:].copy();y=yr.copy()
 if replace180:x[-1]=ec(S['M1_headP180'][1])
 if replace365:y[-1]=ec(S['M1_headP365'][1])
 calc(f'keep3{keep}_linear180{replace180}_linear365{replace365}',x,y)
a=pd.read_csv('stages.csv').query('cut==0.95').set_index('stage')
path=['M0','M1exact','M1_head','M1_noWeight','old000','old100','old101','pool101','pool111','M5','M6']
h=a.loc[path].copy();h['delta_pp']=h.share.diff()*100;h.to_csv('waterfall.csv')
# swap consensus masks separately
l=np.load('high.npz');swaps=[]
for f,t in zip(path,path[1:]):
 def prop(i,j):return mo[l[i+'P180']&l[j+'P365']].mean()
 d1=(prop(t,f)-prop(f,f)+prop(t,t)-prop(f,t))/2
 swaps.append(dict(before=f,after=t,pp180=d1*100,pp365=(prop(t,t)-prop(f,f)-d1)*100))
save(swaps,'window_split')
save(out,'heads_swap')
rows=[]
for al in ['pool','loco']:
 for order in permutations(range(4)):
  z=[0]*4
  def state():return (al if z[0] else 'old')+''.join(map(str,z[1:]))
  for i in order:
   b=state();z[i]=1;c=state()
   rows.append(dict(target=al,order=str(order),factor=['alignment','ln','L2','cellZ'][i],start=b,end=c,pp=100*(a.loc[c,'share']-a.loc[b,'share'])))
save(rows,'paths')
ag=pd.DataFrame(rows).groupby(['target','factor']).pp.agg(['min','mean','max']);ag.to_csv('order.csv')
print(pd.DataFrame(out).round(4));print(ag)
print(pd.DataFrame(swaps).round(2))
print(a.loc[['M0','M5','M6'],['defined','above','looMin','looMax','donor_median']])
