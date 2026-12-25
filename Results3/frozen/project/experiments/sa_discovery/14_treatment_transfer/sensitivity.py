from compare14 import *
import statsmodels.formula.api as sf
from scipy.stats import fisher_exact
a=pd.read_csv('individual.csv')
out=[];rows=[];burden=[];checks=[]
for st,x in d[~d.HC].groupby('study'):
 ids=set(x[x.month==0].person)&set(x[x.month>0].person)
 g=x[x.person.isin(ids)].copy()
 for k in M:
  b=g[g.month==0][k];g['v']=(g[k]-b.mean())/b.std()
  f=sf.mixedlm('v~month',g,groups=g.person).fit(reml=True,method='powell',disp=False)
  assert f.converged
  lo,hi=f.conf_int().loc['month']
  out.append(dict(study=st,k=k,n=len(ids),obs=len(g),beta=f.params.month,lo=lo,hi=hi,p=f.pvalues.month))
 for field in (['diabetes','site'] if st=='GSE181143' else ['diabetes','outcome']):
  h=g.dropna(subset=[field]).copy()
  for k in ['P365','DE50','difference']:
   b=g[g.month==0]
   h['v']=sum(c*(h[j]-b[j].mean())/b[j].std() for j,c in ([('P365',1),('DE50',-1)] if k=='difference' else [(k,1)]))
   f=sf.mixedlm('v~C(month)*C('+field+')',h,groups=h.person).fit(reml=True,method='powell',disp=False)
   sel=[i for i,k1 in enumerate(f.fe_params.index) if ':' in k1]
   w=f.wald_test(np.eye(len(f.params))[sel],scalar=True)
   assert f.converged
   rows.append(dict(study=st,k=k,field=field,n=h.person.nunique(),obs=len(h),p=float(w.pvalue)))
 # complete path summary and empirical reference return
 for k in ['P365','DE50']:
  u=a.query('study==@st and k==@k')
  for e,v in [('all',u)]+list(u.groupby('outcome')):
   z=v.rebound.dropna()
   burden.append(dict(study=st,k=k,event=e,n=len(z),rebound=z.sum(),back=v.back_to_base.sum(),complete=v.mean_burden.count(),mean_burden=v.mean_burden.median()))
save(out,'mixed',['p']);save(rows,'interactions',['p']);save(burden,'course')
hc=d[d.HC].groupby('person')[M].mean()
for k in M:
 p=d.query("study=='GSE181143' and not HC").pivot(index='person',columns='month',values=k).dropna(subset=[0,6])
 for q in [.90,.95]:
  lim=hc[k].quantile(q);v=p[p[0]>lim]
  checks.append(dict(k=k,q=q,n=len(v),first_M2=sum(v[2]<=lim),first_M6=sum((v[2]>lim)&(v[6]<=lim)),high_both=sum((v[2]>lim)&(v[6]>lim)),missing2=v[2].isna().sum(),up_again=sum((v[2]<=lim)&(v[6]>lim))))
save(checks,'first_return')
# sensitivity: require same signatures within each participant across both visits
raw=pd.read_csv('../04_treatment_discordance/tables/observations.csv').query("study=='Brazil'")
b=raw.pivot(index=['person','month'],columns='score',values='value')
label=raw.groupby('person').outcome.first()
r=[];ad=[];jack=[]
def check(st,k,mode,t,v,event,good):
 v=v[v.event.isin([event,good])].dropna().copy()
 v['ev']=v.event.eq(event).astype(int);x=v[v.ev==1];y=v[v.ev==0]
 if min(len(x),len(y))<3:return
 stat=mannwhitneyu(x.end,y.end,method='asymptotic')
 add=dict(study=st,k=k,mode=mode,t=t,event=event,n=len(x),ref_n=len(y))
 r.append(dict(**add,med=x.end.median(),ref=y.end.median(),auc=stat.statistic/len(x)/len(y),p=stat.pvalue))
 if t==0:return
 f=sf.ols('end~base+ev',v).fit(cov_type='HC3')
 l,h=f.conf_int().loc['ev']
 ad.append(dict(**add,coef=f.params.ev,lo=l,hi=h,p=f.pvalues.ev))
for t in [0,2,6]:
 x=b.xs(0,level=1);y=b.xs(t,level=1).reindex(x.index);ok=x.notna()&y.notna()
 for n in [11,16,20,22]:
  v=pd.DataFrame(dict(base=x.where(ok).median(1),end=y.where(ok).median(1),event=label.reindex(x.index))).loc[ok.sum(1)>=n]
  for e in ['Failure','Recurrence','Death']: check('Brazil','median',str(n),t,v,e,'Cure')
 for col in x:
  m=ok.drop(columns=col);v=y[m.columns].where(m).median(1).where(m.sum(1)>=11).dropna()
  for e in ['Recurrence','Death']:
   u=v[label.reindex(v.index)==e];c=v[label.reindex(v.index)=='Cure']
   if len(u)>2:jack.append(dict(t=t,excluded=col,event=e,n=len(u),m=len(c),auc=mannwhitneyu(u,c).statistic/len(u)/len(c)))
for st,klist,bad,good,ts in [('UK',['CRP','proxy5'],['positive'],'negative',[.46,1.84]),('TANDEM',['P365','DE50'],['Poor'],'Good',[.46,2,6]),('Gambia',['proxy4'],['Failure','Relapse'],'Cure',[2,4,6])]:
 for k in klist:
  z=a.query("study==@st and k==@k")
  for e in bad:
   for t in ts:
    v=z[['base','level_'+str(t),'outcome']].copy();v.columns=['base','end','event']
    if k=='CRP':v[['base','end']]=np.log1p(v[['base','end']])
    check(st,k,'paired',t,v,e,good)
save(r,'coverage',['p']);save(ad,'adjusted',['p']);save(jack,'leave_signature_out')
print('ok')
