from compare14 import *
V='../06_treatment_singlecell_mapping/verified/'
old=pd.read_csv('../04_treatment_discordance/tables/observations.csv')
old.month=old.month.round(2)
orig=pd.read_csv(V+'clinical_2x2.csv').query("stratum=='all'")
ref={'TANDEM':'Good','UK':'negative','Gambia':'Cure','Brazil':'Cure'}
bad={'TANDEM':['Poor'],'UK':['positive'],'Gambia':['Failure','Relapse'],'Brazil':['Failure','Recurrence','Death']}
from scipy.stats import fisher_exact
raw=[];results=[];counts=[];person=[];diff=[];checks=[]
def analyze(st,k,wide,labels,times):
 assert wide.index.is_unique
 w=wide.reindex(columns=times)
 w=w.loc[w[0].notna()]
 end=times[-1];early=times[-2] if st!='Gambia' else 2
 z=pd.DataFrame(index=w.index)
 z['base']=w[0]
 for t in times[1:]:
  z['level_'+str(t)]=w[t];z['change_'+str(t)]=w[t]-w[0]
  z['down_'+str(t)]=(w[t]<w[0]).where(w[t].notna()).astype(float)
 pair=w[[0,early,end]].dropna()
 z['late_change']=pair[end]-pair[early]
 j=pair[pair[early]<pair[0]]
 z['rebound']=(j[end]>j[early]).astype(float)
 z['back_to_base']=(j[end]>=j[0]).astype(float)
 z['any_reversal']=(pair[end]>pair[early]).astype(float)
 z['relative_terminal']=w[end]-w[0]
 complete=w.dropna()
 z['mean_burden']=pd.Series(np.trapz(complete.to_numpy(),x=times,axis=1)/end,index=complete.index)
 z['mean_vs_base']=z.mean_burden-z.base
 z['terminal_after_drop']=w.loc[w[end]<w[0],end]
 z=z.drop(columns='relative_terminal')
 z['outcome']=labels.reindex(z.index);z.index.name='person'
 person.append(z.reset_index().assign(study=st,k=k))
 if st not in ref:return z
 for event in bad[st]:
  for var in z.columns[:-1]:
   v=z[z.outcome.isin([event,ref[st]])].dropna(subset=[var])
   x=v[v.outcome==event][var].values;y=v[v.outcome==ref[st]][var].values
   n,m=len(x),len(y)
   key=dict(study=st,k=k,event=event,var=var,n=n,ref_n=m)
   binary=var.startswith('down_') or var in ['rebound','back_to_base','any_reversal']
   if binary:
    a=int(x.sum());b=int(y.sum())
    l,h=proportion_confint(a,n,method='wilson') if n else [np.nan]*2
    rl,rh=proportion_confint(b,m,method='wilson') if m else [np.nan]*2
    counts.append(dict(**key,yes=a,ref_yes=b,lo=l,hi=h,rl=rl,rh=rh,p=fisher_exact([[a,n-a],[b,m-b]]).pvalue if min(n,m)>=2 else np.nan))
   elif min(n,m):
    a=mannwhitneyu(x,y,method='asymptotic')
    lo=hi=np.nan
    if min(n,m)>=3 and (not k.endswith('_pnorm')):
     ix=rng.integers(n,size=(2000,n));iy=rng.integers(m,size=(2000,m))
     lo,hi=ci((rankdata(np.c_[x[ix],y[iy]],axis=1)[:,:n].mean(1)-(n+1)/2)/m)
    results.append(dict(**key,median=np.median(x),ref_median=np.median(y),auc=a.statistic/n/m,lo=lo,hi=hi,p=a.pvalue if min(n,m)>=3 else np.nan))
 return z
for st,g in d[~d.HC].groupby('study'):
 for k in M:
  w=g.pivot(index='person',columns='month',values=k)
  labs=g.groupby('person').outcome.first()
  z=analyze(st,k,w,labs,[0,2,6] if st=='GSE181143' else [0,.46,2,6])
  if st=='TANDEM':
   if k=='P365':v=z;continue
   for col in ['base','level_0.46','level_2','level_6','change_0.46','change_2','change_6','late_change','mean_burden','mean_vs_base']:
    both=pd.concat([v[col],z[col],labs],axis=1).dropna()
    x=both[both.outcome=='Poor'].iloc[:,:2].values;y=both[both.outcome=='Good'].iloc[:,:2].values
    n,m=len(x),len(y);ix=np.vstack([np.arange(n),rng.integers(n,size=(3000,n))]);iy=np.vstack([np.arange(m),rng.integers(m,size=(3000,m))])
    a=(rankdata(np.concatenate([x[ix],y[iy]],axis=1),axis=1)[:,:n].mean(1)-(n+1)/2)/m
    val=a[:,0]-a[:,1];l,h=ci(val[1:])
    diff.append(dict(k=k,var=col,n=n,ref_n=m,auc=a[0,0],other=a[0,1],delta=val[0],lo=l,hi=h,p=min(1,2*(1+min(sum(val[1:]<=0),sum(val[1:]>=0)))/3001)))
for st,ts in [('UK',[0,.46,1.84]),('Brazil',[0,2,6]),('Gambia',[0,2,4,6])]:
 g=old[old.study.eq(st)&old.month.isin(ts)]
 assert g.groupby('person').outcome.nunique().max()==1
 labs=g.groupby('person').outcome.first()
 for k,q in g.groupby('score'):
  analyze(st,k,q.pivot(index='person',columns='month',values='value'),labs,ts)
 if st=='Brazil':
  b=g.pivot(index=['person','month'],columns='score',values='value')
  assert b.shape[1]==22
  a=b.median(axis=1).where(b.count(axis=1)>=11).unstack()
  analyze(st,'median11',a,labs,ts)
  for t in [2,6]:
   diffb=b.xs(t,level=1)-b.xs(0,level=1);v=diffb[diffb.count(axis=1)>=11]
   for e,r in orig.query("study=='Brazil' and metric=='majority'").iterrows():
    if (t==2)!=(r.visit=='M2'):continue
    for group in ['adverse','reference']:
     sub=v[labs.reindex(v.index)==r[group]]
     assert len(sub)==r[group+'_n'] and ((sub<0).sum(1)>sub.count(axis=1)/2).sum()==r[group+'_down']
save(counts,'patterns',['p']);save(diff,'endpoint_delta',['p'])
save(results,'endpoints',['p']);save(pd.concat(person),'individual')
x=pd.DataFrame(counts)
for j,r in orig.query("metric in ['P365','proxy5','proxy4','CRP']").iterrows():
 t={'W2':'0.46','W8':'1.84','M2':'2','M4':'4','M6':'6'}[r.visit]
 if r.study=='Gambia' and t=='0.46':continue
 a=x[(x.study==r.study)&(x.k==r.metric)&(x.event==r.adverse)&(x['var']=='down_'+t)].iloc[0]
 assert list(a[['n','yes','ref_n','ref_yes']])==list(r[['adverse_n','adverse_down','reference_n','reference_down']]),(r.study,a,r)
save(orig.query("metric in ['P365','majority','proxy5','proxy4','CRP','both']"),'prior_check')
print('verified')

