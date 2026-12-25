from pathlib import Path
import pandas as pd,numpy as np,joblib
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
P=Path('../../gm_validation/03_submission_package');V=Path('../06_treatment_singlecell_mapping/verified')
X=pd.read_pickle('../13_progression_treatment/X.pkl')
d=pd.read_csv(V/'clinical_scores.csv').dropna(subset=['P365']).set_index('biological_sample_key')
assert X.index.is_unique and set(X.index)==set(d.index)
X=X.loc[d.index];assert not d.duplicated(['person','month']).any()
d.month=d.month.round(2)
B=joblib.load('../../../FINAL_RELEASE/RESULTS/CORE/01_SHARED_BULK_LOG2CPM.joblib')
outs=[];audit=[];coef=[]
for dest,src in [('GSE79362','GSE94438'),('GSE94438','GSE79362')]:
 u=pd.read_csv(P/dest/'landmarks.csv').query('cohort==@src and y365>=0')
 n=pd.read_csv(P/dest/'counts.csv').query("model=='P365'").iloc[0]
 assert [len(u),u.participant_id.nunique(),u.y365.sum()]==[n.samples,n.ids,n.positive_samples]
 assert not set(d.sample_id)&set(pd.read_csv(P/dest/'alignment_manifest.csv').GSM)
 assert not set(u.GSM)&set(d.sample_id)
 y=u.y365.values;w=1/u.groupby('participant_id').GSM.transform('size').values
 A=B.loc[u.GSM,X.columns].to_numpy(float)*np.log(2)
 sc=StandardScaler().fit(A);z=sc.transform(A);xt=sc.transform(X.values)
 diff=np.average(z[y==1],axis=0,weights=w[y==1])-np.average(z[y==0],axis=0,weights=w[y==0])
 order=np.argsort(diff);weights={'DEall':diff/sc.scale_}
 for k in [50,100]:
  v=np.zeros(len(diff));v[order[:k//2]]=-2/k;v[order[-k//2:]]=2/k
  weights['DE'+str(k)]=v;weights['DEz'+str(k)]=v/sc.scale_
 for name,genes in [('six','IFIT3 LAP3 MX1 IFI44L XAF1 GBP1'.split()),('IFN',pd.read_csv(next(P.parent.glob('06_*/ifn_union.csv'))).gene)]:
  v=X.columns.isin(genes);weights[name]=v/v.sum()/sc.scale_
 for name in ['Ridge','PCA32']:
  pc=PCA(32,svd_solver='full').fit(z) if name=='PCA32' else None
  lr=LogisticRegression(C=.001,solver='liblinear',max_iter=1000,random_state=20260727).fit(pc.transform(z) if pc else z,y,sample_weight=w)
  assert lr.n_iter_[0]<1000
  weights[name]=(lr.coef_[0]@pc.components_ if pc else lr.coef_[0])/sc.scale_
 out=pd.DataFrame(index=d.index)
 for name,b in weights.items():
  r=A@b;mu=np.average(r,weights=w);sd=np.average((r-mu)**2,weights=w)**.5
  out[name]=(X.values@b-mu)/sd
  audit.append(dict(source=src,method=name,n=len(u),people=n.ids,positive=n.positive_ids,genes=np.count_nonzero(b),mean=mu,sd=sd))
  weights[name]=b/sd
 coef.append(pd.DataFrame(weights,index=X.columns).assign(source=src))
 outs.append(out)
assert np.allclose(d.P365,(d.GSE79362+d.GSE94438)/2)
a=(outs[0]+outs[1])/2
pd.concat(coef).to_csv('weights.csv.gz');pd.DataFrame(audit).to_csv('training.csv',index=False)
d.join(a).to_csv('scores.csv');print(d.shape,a.shape)

