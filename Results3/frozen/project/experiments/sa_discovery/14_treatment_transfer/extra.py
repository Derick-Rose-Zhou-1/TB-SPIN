from compare14 import *
from pathlib import Path
import hashlib
import statsmodels.formula.api as sf
X=pd.read_pickle('../13_progression_treatment/X.pkl').loc[d.biological_sample_key]
d['three']=((X.GBP5+X.DUSP3)/2-X.KLF2).values
out=[];slopes=[];sens=[];status=[]
for st,x in d[~d.HC].groupby('study'):
 ids=set(x[x.month==0].person)&set(x[x.month>0].person)
 g=x[x.person.isin(ids)].copy()
 b=g[g.month==0].set_index('person')
 for k in M[1:]+['three']:
  g['dif']=(g.P365-b.P365.mean())/b.P365.std()-(g[k]-b[k].mean())/b[k].std()
  f=sf.mixedlm('dif~month',g,groups=g.person).fit(reml=True,method='powell',disp=False)
  assert f.converged
  l,h=f.conf_int().loc['month']
  slopes.append(dict(study=st,k=k,n=len(ids),obs=len(g),slope=f.params.month,lo=l,hi=h,p=f.pvalues.month))
 for t,y in g[g.month>0].groupby('month'):
  u=b.loc[y.person];n=len(u)
  v=u.three.values;w=y.three.values;boot=rng.integers(n,size=(3000,n));I=np.vstack([np.arange(n),boot])
  a=auc(v,w,I);l,h=ci(a[1:]);da=auc(u.P365.values,y.P365.values,I)-a
  al,ah=ci(da[1:])
  out.append(dict(study=st,t=t,n=n,down=sum(v>w),auc=a[0],lo=l,hi=h,delta=da[0],al=al,ah=ah))
  for k in ['P365','DE50','three']:
   for cutoff in [0,.25,.5]:
    z=(u[k].values-y[k].values)/b[k].std()
    sens.append(dict(study=st,t=t,k=k,cut=cutoff,down=sum(z>cutoff),n=n))
  for k in ['P365','DE50']:
   x0=u[k].values;xt=y[k].values;sel=xt<x0
   if st=='TANDEM':
    for outcome in ['Good','Poor']:
     mask=y.outcome.eq(outcome).values
     status.append(dict(study=st,k=k,t=t,event=outcome,n=mask.sum(),down=sum(mask&sel),ref='none'))
save(status,'tandem_counts');save(out,'published');save(slopes,'slope_difference',['p']);save(sens,'thresholds')
z=pd.read_csv('individual.csv')
u=z.query("study=='Brazil' and k=='median11'")
audit=[]
for e,g in u.groupby('outcome'):
 audit.append(dict(event=e,n=len(g),base=g.base.count(),m2=g.level_2.count(),eot=g.level_6.count(),both=g.mean_burden.count()))
save(audit,'attrition')
v=pd.read_csv('endpoints.csv')
print(v.groupby('study').p.count())
print(pd.DataFrame(out).round(4))
print(pd.read_csv('slope_difference.csv').query('k=="DE50"'))
print(pd.DataFrame(audit))
for name in ['transfer','contrasts','endpoints','patterns','endpoint_delta','adjusted']:
 x=pd.read_csv(name+'.csv');print(name,len(x),x.p.count(),sum(x.q_p<.05))

