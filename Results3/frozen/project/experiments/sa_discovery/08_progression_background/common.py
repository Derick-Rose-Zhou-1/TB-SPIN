import numpy as np,pandas as pd
from pathlib import Path
from scipy.stats import spearmanr,rankdata,wilcoxon,false_discovery_control as bh
from sklearn.linear_model import LogisticRegression
from concurrent.futures import ThreadPoolExecutor
l=Path('../07_mirror_diagnosis/verified');v=Path('../06_treatment_singlecell_mapping/verified')
p=Path('../../gm_validation/03_submission_package');rel=Path('../../../FINAL_RELEASE')
def read(f):return pd.read_csv(f,low_memory=False)
def save(x,k):pd.DataFrame(x).to_csv(k+'.csv',index=False,float_format='%.12g')
def rank(x):
 a=rankdata(x,axis=0);a-=a.mean(axis=0)
 return a/np.maximum(np.linalg.norm(a,axis=0),1e-18)
def stats(x):
 a=x[0];b=x[1:];n=len(x);lo,hi=np.quantile(b,[.025,.975])
 return dict(r=a,lo=lo,hi=hi,mean=b.mean(),p_abs=(1+sum(abs(b)>=abs(a)))/n,p_tail=min(1,2*(1+min(sum(b>=a),sum(b<=a)))/n))
def adjust(x,keys):
 x=pd.DataFrame(x)
 for k in ['pw','p_abs','p_tail','psign']:
  if k in x:x['q'+k[1:]]=x.groupby(keys)[k].transform(lambda a: bh(a.to_numpy()))
 return x
tasks=['P180','P365','P180_365'];heads=['GSE181143','TANDEM','pooled']
u=read(p/'landmarks.csv')
Y=u[['y_true','y365','late']].values
def shuffle(meta,y,n,seed):
 blocks={}
 for _,g in meta.groupby('participant_id'):
  blocks.setdefault((g.cohort.iloc[0],tuple(g.y365>=0)),[]).append(g.index.to_numpy())
 rng=np.random.default_rng(seed);a=np.tile(np.arange(len(y)),(n,1))
 for i in range(n):
  for h in blocks.values():
   z=np.asarray(h);a[i,z]=z[rng.permutation(len(z))]
 return y[a]
def weights(meta,lab):
 ids=pd.factorize(meta.participant_id)[0];st=pd.factorize(meta.cohort)[0];ns=st.max()+1
 ok=lab>=0
 def w(k):
  cnt=np.bincount(ids[k]);a=1/cnt[ids[k]]
  wt=np.zeros(len(k));wt[k]=a/np.bincount(st[k],weights=a)[st[k]]*np.count_nonzero(cnt)/ns
  return wt
 return np.stack([w(k) for k in ok])
def train(x,yy,wt):
 out=[]
 for y,w in zip(yy,wt):
  good=w>0;a=x[good];mu=a.mean(0);sd=a.std(0);sd[sd==0]=1
  model=LogisticRegression(solver='liblinear',C=.001,max_iter=1000,random_state=20260727).fit((a-mu)/sd,y[good],sample_weight=w[good])
  b=model.coef_[0]/sd;out.append(np.r_[b,model.intercept_[0]-mu@b])
 return np.asarray(out)
