import numpy as np,pandas as pd
from scipy.stats import wilcoxon,binomtest,false_discovery_control as bh,rankdata,mannwhitneyu
import statsmodels.api as sm
from statsmodels.stats.proportion import proportion_confint
rng=np.random.default_rng(20260727)
d=pd.read_csv('scores.csv')
M=['P365','DE50','DE100','DEall','Ridge','PCA32','six','IFN','DEz50','DEz100']
d['diabetes']=np.where(d.dm.isin(['Diabetes','TB-DM']),'DM','other')
def save(rows,name,ps=[]):
 x=pd.DataFrame(rows)
 for p in ps:
  i=x[p].notna();x.loc[i,'q_'+p]=bh(x.loc[i,p].values)
 x.to_csv(name+'.csv',index=False)
def test(x):return wilcoxon(x).pvalue if np.any(x) else 1.
def ci(x):return np.quantile(x,[.025,.975])
def auc(x,y,ix):
 n=len(x)
 return (rankdata(np.c_[x[ix],y[ix]],axis=1)[:,:n].mean(1)-(n+1)/2)/n
if __name__=='__main__':
 rates=[];delta=[];cond=[];sub=[];hc=[];norm=[];inter=[];traj=[]
 for st,g in d[~d.HC].groupby('study'):
  base=g[g.month==0].set_index('person')
  ids=base.index.intersection(g[g.month>0].person)
  b=base.loc[ids];sd=b[M].std()
  print(st,len(ids))
  if st=='GSE181143':
   H=d[d.HC].groupby(['person','site'])[M].mean().reset_index()
   assert len(H)==73
   for ref,h in [('all',H)]+list(H.groupby('site')):
    for k in M:
     lo,hi=h[k].quantile([.05,.95])
     hc.append(dict(ref=ref,k=k,n=len(h),p05=lo,p95=hi))
     for t,y in g[(g.month>0)&g.person.isin(ids)].groupby('month'):
      z=y if ref=='all' else y[y.site==ref]
      v=z.set_index('person')[k];u=b.loc[v.index,k]
      norm.append(dict(ref=ref,k=k,t=t,n=len(v),baseline_high=sum(u>hi),end_high=sum(v>hi),down_still_high=sum((v<u)&(v>hi)),returned=sum((u>hi)&v.between(lo,hi)),below=sum((u>hi)&(v<lo)),new_high=sum((u<=hi)&(v>hi))))
  for t,y in g[(g.month>0)&g.person.isin(ids)].groupby('month'):
   y=y.set_index('person');u=b.loc[y.index];n=len(y)
   boot=rng.integers(n,size=(3000,n));I=np.vstack([np.arange(n),boot])
   drop=(u[M]-y[M])/sd
   aa={}
   for k in M:
    x=drop[k].values;pos=x>0;l,h=ci(x[boot].mean(1));a=auc(u[k].values,y[k].values,I);aa[k]=a
    al,ah=ci(a[1:]);rl,rh=proportion_confint(pos.sum(),n,method='wilson')
    rates.append(dict(study=st,t=t,k=k,n=n,down=sum(pos),rate=pos.mean(),rl=rl,rh=rh,effect=x.mean(),lo=l,hi=h,p=test(x),auc=a[0],al=al,ah=ah))
    for field in (['site','diabetes'] if st=='GSE181143' else ['diabetes']):
     groups=[]
     for tag,r in y.groupby(field):
      v=drop.loc[r.index,k];groups.append(v)
      sub.append(dict(study=st,field=field,tag=tag,k=k,t=t,n=len(v),down=sum(v>0),effect=v.mean(),p=test(v)))
     inter.append(dict(study=st,t=t,field=field,k=k,p=mannwhitneyu(*groups).pvalue))
    if k=='P365':continue
    v=drop.P365.values;dif=v-x;z=(v>0).astype(int)-pos;ab=sum(z==1);ba=sum(z==-1)
    l,h=ci(dif[boot].mean(1));rl,rh=ci(z[boot].mean(1));a=aa['P365']-a;al,ah=ci(a[1:])
    delta.append(dict(study=st,t=t,k=k,n=n,V_only=ab,other_only=ba,rate=z.mean(),rl=rl,rh=rh,mcn=binomtest(ab,ab+ba).pvalue if ab+ba else 1.,effect=dif.mean(),lo=l,hi=h,p=test(dif),dauc=a[0],al=al,ah=ah))
    if k in ['IFN','six']:continue
    for target,ref in [('P365',k),(k,'P365')]:
     fit=sm.OLS(drop[target],sm.add_constant(drop[[ref,'IFN']])).fit(cov_type='HC3')
     l,h=fit.conf_int().iloc[0]
     cond.append(dict(study=st,t=t,target=target,ref=ref,n=n,intercept=fit.params.iloc[0],lo=l,hi=h,p=fit.pvalues.iloc[0],R2=fit.rsquared))
  y=g[g.person.isin(ids)&(g.month>0)].copy()
  dx=(b.loc[y.person,M].set_axis(y.index)-y[M])/sd
  for k in M[1:]:
   for target,ref in [('P365',k),(k,'P365')]:
    A=pd.get_dummies(y.month,dtype=float)
    if k!='IFN':A['IFN']=dx.IFN
    A[ref]=dx[ref]
    f=sm.OLS(dx[target],A).fit(cov_type='cluster',cov_kwds={'groups':y.person})
    w=f.wald_test(np.eye(len(A.columns))[:y.month.nunique()],scalar=True)
    traj.append(dict(study=st,target=target,ref=ref,n=len(ids),obs=len(y),p=float(w.pvalue),terms=str(f.params.to_dict())))
 save(traj,'trajectory',['p']);save(rates,'transfer',['p']);save(delta,'contrasts',['mcn','p']);save(sub,'subgroups',['p']);save(inter,'heterogeneity',['p']);save(hc,'hc');save(norm,'normalization');save(cond,'conditional',['p'])
