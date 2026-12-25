from base import *
import joblib
from scipy.optimize import minimize
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from lifelines.statistics import proportional_hazard_test
rng=np.random.default_rng(20261227)
def cox(X,y,t):
 # Cox Breslow partial likelihood, summed loss + 1000/2 ||beta||^2
 o=np.argsort(-t);y=y[o];x=X[o];t=t[o];n=len(y)
 last=np.searchsorted(-t,-t,side='right')-1
 def fn(b):
  s=x@b;a=np.exp(s);r=a.cumsum()[last]
  h=np.bincount(last,weights=y/r,minlength=n)[::-1].cumsum()[::-1]
  return (np.log(r)-s)@y+500*b@b,x.T@(a*h-y)+1000*b
 z=minimize(fn,np.zeros(32),jac=True,method='L-BFGS-B',options={'ftol':1e-12})
 assert z.success
 return z.x
def cstats(g,s):
 x=pd.DataFrame(dict(time=g.time_to_event_or_censor_days.values,event=g.y_true.values,z=(s-s.mean())/s.std(ddof=0)))
 assert x.time.min()>0
 m=CoxPHFitter().fit(x,'time','event');v=m.summary.iloc[0]
 return dict(hr=np.exp(v.coef),lo=v['exp(coef) lower 95%'],hi=v['exp(coef) upper 95%'],p=v.p,C=concordance_index(x.time,-s,x.event),PH=proportional_hazard_test(m,x,time_transform='rank').summary.p.iloc[0])
audit=[];clinical=[];surv=[];W={};logs=[];nulls=[]
for (f,k),a in []:
 g=a.merge(E,on=['participant_id','endpoint','GSM','y_true'],validate='one_to_one')
 assert len(g)==len(a)
 d=dict(test=f,task=k,n=g.participant_id.nunique(),events=g[g.y_true==1].participant_id.nunique())
 audit.append(dict(**d,rows=len(g),nonzero=sum(g.visit_number!=0),no_time=sum(g.time_to_event_or_censor_days<=0)))
 if k=='E_COX':surv.append(dict(**d,mode='archive',**cstats(g,g.score.values)))
 else:clinical.append(dict(**d,mode='archive',**bootstrap(g.y_true.values,g.score.values,g.participant_id)))

print(surv,flush=True)
bulk=joblib.load(R/'RESULTS/CORE/01_SHARED_BULK_LOG2CPM.joblib')
genes=pd.read_table(R/'RESULTS/CORE/01_SHARED_GENE_LIST.tsv').gene_symbol
cal=np.load(U/'cal.npz')
u=load(P/'landmarks')
# 03 heads + 08 null means. Recompute held-out predictions from raw bulk.
for f,src in zip(folds,folds[::-1]):
 man=set(load(P/f/'alignment_manifest').GSM)
 assert not man&set(E[E.cohort.isin([third,f])].GSM)
 ids=E.GSM.unique()
 x=pd.DataFrame(align(f,bulk.loc[ids,genes].values*np.log(2)),index=ids)
 assert abs(x.loc[u.GSM].values-cal[f]).max()<1e-4
 for k in ['Cox']:
  if k in tasks:
   a=load(P/f/'heads').query('model==@k').iloc[0,2:].to_numpy(float)
   raw=np.roll(a,-1)
   mu=cal[f+k][1:].mean(0)
   te=load(P/f/'predictions').query('task==@k').rename(columns={'y':'y_true'})
   assert spearmanr(x.loc[te.GSM].values@raw[:-1],te.P).statistic>.99999
   if k=='P180':extra=E.query("endpoint=='E_6M' and cohort==@third")
   else:extra=None
  else:
   g=E.query("endpoint=='E_ALL' and visit_number==0 and time_to_event_or_censor_days>0").copy()
   assert set(g.GSM)<=set(E.query("endpoint=='E_COX'").GSM)
   if 'cap' in sys.argv:
    g.loc[g.time_to_event_or_censor_days>540,'y_true']=0;g['time_to_event_or_censor_days']=g.time_to_event_or_censor_days.clip(upper=540)
   tr=g[g.cohort==src];te=g[g.cohort==f];extra=g[g.cohort==third]
   assert tr.participant_id.is_unique and te.participant_id.is_unique and not set(te.participant_id)&set(tr.participant_id)
   y=tr.y_true.values;t=tr.time_to_event_or_censor_days.values
   X=x.loc[tr.GSM].values;mean=X.mean(0);sd=X.std(0);Z=(X-mean)/sd
   def fit(j):
    if k=='Cox':b=cox(Z,y[j],t[j]);ic=0
    else:
     mod=LogisticRegression(C=.001,solver='liblinear',random_state=20260727).fit(Z,y[j]);b=mod.coef_[0];ic=mod.intercept_[0]
    return np.r_[b/sd,ic-mean@(b/sd)]
   raw=fit(np.arange(len(y)));mu=np.mean([fit(rng.permutation(len(y))) for _ in range(2000)],axis=0)
  for h,b in [('raw',raw),('adj',raw-mu)]:
   W[f+k+h]=b
   for q in [te,extra]:
    if q is None:continue
    z=x.loc[q.GSM].values@b[:-1]+b[-1]
    logs.extend([dict(fold=f,test=f if q is te else third,task=k,mode=h,GSM=i,score=j) for i,j in zip(q.GSM,z)])
    if q is extra:continue
    d=dict(test=f,task=k,n=q.participant_id.nunique(),events=q[q.y_true==1].participant_id.nunique(),mode=h)
    if k=='Cox':surv.append(dict(**d,**cstats(q,z)))
    else:clinical.append(dict(**d,**bootstrap(q.y_true.values,z,q.participant_id)))
  print(f,k,flush=True)
g0=g;prefix='cap' if 'cap' in sys.argv else 'visit';np.savez(prefix+'.npz',**W)
log=pd.DataFrame(logs);save(log,prefix+'_predictions')
for (k,h),g in log[log.test==third].groupby(['task','mode']):
 ep={'P180':'E_6M','ALL':'E_ALL','Cox':'E_COX'}[k]
 q=g0.query('cohort==@third')
 z=g.groupby('GSM').score.mean().loc[q.GSM].values
 d=dict(test=third,task=k,n=q.participant_id.nunique(),events=q[q.y_true==1].participant_id.nunique(),mode=h)
 if k=='Cox':surv.append(dict(**d,**cstats(q,z)))
 else:clinical.append(dict(**d,**bootstrap(q.y_true.values,z,q.participant_id)))
save(surv,prefix+'_cox')

