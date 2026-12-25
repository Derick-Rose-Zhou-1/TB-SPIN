from common13 import *
from scipy.optimize import minimize
from concurrent.futures import ProcessPoolExecutor
from lifelines.utils import concordance_index
import sys
sys.path.insert(0,'../12_result3')
from base import E,R,align
exec('def cox('+Path('../12_result3/visit.py').read_text().split('def cox(')[1].split('def cstats')[0])
u=read(P/'landmarks')
def run(arg):
 f,k=arg;rng=np.random.default_rng(5937+Q.index(f))
 x=pd.read_pickle('idx_'+f+'.pkl')
 if k in ['Cox','ALL']:
  a=E.query("endpoint=='E_ALL' and visit_number==0 and time_to_event_or_censor_days>0 and cohort in @Q").rename(columns={'y_true':'y'})
 else:
  col='y365' if k=='P365' else 'late'
  a=u[(u.visit_number==0)&(u[col]>=0)].sort_values('GSM').drop_duplicates('participant_id').rename(columns={col:'y'})
 assert a.participant_id.is_unique
 g=a[a.cohort!=f];t=a[a.cohort==f]
 y=g.y.values;z=t.y.values
 A=x.loc[g.GSM].values;B=x.loc[t.GSM].values;B=(B-A.mean(0))/A.std(0);A=(A-A.mean(0))/A.std(0)
 n=2000 if k=='Cox' else 10000
 def model(ix):
  if k=='Cox':return cox(A,y[ix],g.time_to_event_or_censor_days.values[ix])
  return LogisticRegression(solver='liblinear',C=.001,random_state=20260727).fit(A,y[ix]).coef_[0]
 W=np.stack([model(np.arange(len(y)))]+[model(rng.permutation(len(y))) for i in range(n)])
 S=W@B.T
 if k=='Cox':
  time=t.time_to_event_or_censor_days.values
  metric=np.array([concordance_index(time,-s,z) for s in S])
  fixed=np.array([concordance_index(time,-rng.permutation(S[0]),z) for i in range(n)])
 else:
  metric=(rankdata(S,axis=1)[:,z==1].mean(1)-(sum(z)+1)/2)/sum(z==0)
  rr=rankdata(S[0]);fixed=np.array([(rng.permutation(rr)[z==1].mean()-(sum(z)+1)/2)/sum(z==0) for i in range(n)])
 if k in ['ALL','Cox']:
  ref=read('../12_result3/'+('visit_' if k=='Cox' else '')+'predictions').query("test==@f and mode=='raw' and task==@k").set_index('GSM')
  assert spearmanr(ref.loc[t.GSM].score,S[0]).statistic>.99999
 out=[]
 for lab,v in [('train',metric[1:]),('test',fixed)]:
  obs=metric[0];out.append(dict(task=k,test=f,n=len(t),cases=sum(z),side=lab,B=n,metric=obs,lo=np.quantile(v,.025),hi=np.quantile(v,.975),p=min(1,2*(1+min(sum(v>=obs-1e-10),sum(v<=obs+1e-10)))/(n+1))))
 print(f,k,obs,flush=True)
 return out
if __name__=='__main__':
 import joblib
 if not Path('idx_GSE94438.pkl').exists():
  bulk=joblib.load(R/'RESULTS/CORE/01_SHARED_BULK_LOG2CPM.joblib')
  genes=pd.read_table(R/'RESULTS/CORE/01_SHARED_GENE_LIST.tsv').gene_symbol
  ids=E.GSM.unique()
  for f in Q:pd.DataFrame(align(f,bulk.loc[ids,genes].values*np.log(2)),index=ids).to_pickle('idx_'+f+'.pkl')
 with ProcessPoolExecutor(8) as pool:
  out=list(pool.map(run,[(f,k) for f in Q for k in ['P365','late','ALL','Cox']]))
 a=adjust([v for sub in out for v in sub],'side');a['q_four']=a.groupby(['side',a.task.isin(['P365','late'])]).p.transform(lambda v:bh(v.values));save(a,'index_tests')
