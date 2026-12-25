from scipy.special import expit
from pathlib import Path
import numpy as np,pandas as pd,torch,joblib,sys,json
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
R=Path('../../../FINAL_RELEASE').resolve();P=Path('../../gm_validation/03_submission_package');V=Path('../12_result3')
N=R/'PROVENANCE/RECONSTRUCTED_PROVENANCE_ARTIFACT';A=R/'CELL_PROJECTION/18_FINAL_RISK_CELL_LOCK_V4'
sys.path.insert(0,str(R/'CODE/V126_PRODUCTION/tb_state_v126_endpoint_specific'))
import v126_common
v126_common.PROJECT_ROOT=R
import v126_training as t
F=['GSE79362','GSE94438'];K=['P180','P365'];t.seed_all()
def save(rows,name):pd.DataFrame(rows).to_csv(name+'.csv',index=False)
def get(x):return pd.read_parquet(next(x.glob('*parquet')))
def load(p):return torch.load(p,map_location='cpu',weights_only=False)
def init():
 m=pd.read_parquet(V/'cells.parquet',columns=['cell_id','participant_id','disease_group','lineage','subtype','ref','P180raw','P365raw','P180adj','P365adj'])
 old=get(A/'05_FINAL_LABELS').set_index('cell_id').loc[m.cell_id]
 for k in ['6M','12M','Cox']:m[k]=old['TB_STATE_HIGH_'+k].values.astype(bool)
 assert len(m)==214402 and m.ref.sum()==4500 and m.cell_id.is_unique
 return m
if __name__=='__main__':
 m=init();r=m.ref.values
 u=get(A/'02_MODEL_PERCENTILES').set_index('cell_id').loc[m.cell_id]
 def ec(x):
  a=np.sort(x[r]);return (np.searchsorted(a,x)+np.searchsorted(a,x,'right'))/9000
 for k in ['6M','12M','Cox']:assert np.array_equal(ec(u.filter(like='u'+k).median(1).values)>=.95,m[k])
 zold=pd.read_table(R/'CELL_PROJECTION/02_SC_CELL_LATENT.tsv',usecols=['cell_id']+['latent_%02d'%i for i in range(1,33)]).set_index('cell_id').loc[m.cell_id].to_numpy('f')
 znew=np.load('../06_treatment_singlecell_mapping/verified/Z.npy')
 print(zold.shape,znew.shape,np.corrcoef(zold.ravel(),znew.ravel())[0,1],flush=True)
 run=R/'RESULTS/V126_RUN';bulk=joblib.load(R/'RESULTS/CORE/01_SHARED_BULK_LOG2CPM.joblib')
 ep=pd.read_table(run/'02_ENDPOINTS/PARTICIPANT_ENDPOINTS.tsv',low_memory=False)
 orig=pd.read_table(run/'06_OUTER_EVALUATION/V126_OUTER_PREDICTIONS.tsv')
 sources={'v125_model_'+f:R/'CHECKPOINTS/FROZEN_OUTER_SOURCE_ARTIFACTS'/('heldout_'+f)/'LOCKED_FINAL_MODEL.pt' for f in F}
 bundle=t.DataBundle(run=run,sources=sources,endpoints=ep,bulk=bulk,genes=list(bulk.columns),device=torch.device('cpu'))
 W=np.load(V/'heads.npz');U=pd.read_csv(P/'landmarks.csv')
 ss={};rows=[];qa=[];coef={}
 def add(name,val,yp,score,n):
  ss.setdefault(name,{}).setdefault(k,[]).append(val)
  rows.append(dict(stage=name,task=k,heldout=f,n=len(y),train=n,auc=roc_auc_score(y,yp,sample_weight=wt),rho_old=spearmanr(val,score).statistic))
 for fi,f in enumerate(F):
  net=t.load_alignment(bundle,f).eval()
  for j,k in enumerate(K):
   task=['E_6M','E_12M'][j];lab=['y_true','y365'][j];g=U[U[lab]>=0].reset_index(drop=True);tr=(g.cohort!=f).values;te=~tr
   y=g[lab].values[te];wt=1/g[te].groupby('participant_id').GSM.transform('size').values
   b=orig.query('outer_heldout==@f and endpoint==@task').set_index('GSM').loc[g.GSM[te]]
   assert np.array_equal(b.y_true,y)
   base=u[['u6M_m'+str(fi+2),'u12M_m'+str(fi+1)][j]].values
   path=N/'02_RECONSTRUCTED_MODELS'/task/f;meta=json.loads((path/'MODEL_ARTIFACT.json').read_text())
   def oldscore(z):
    if (path/'estimator.joblib').exists():return expit(joblib.load(path/'estimator.joblib').decision_function(joblib.load(path/'scaler.joblib').transform(z)))
    h=torch.nn.Sequential(torch.nn.Linear(32,16),torch.nn.GELU(),torch.nn.Linear(16,1));h.load_state_dict(load(path/'model.pt')['head'])
    with torch.no_grad():return 1/(1+np.exp(-h(torch.tensor(z,dtype=torch.float32)).numpy().ravel()))
   s0=oldscore(zold);print(f,k,'replay',spearmanr(s0,base).statistic,flush=True)
   qa.append(dict(task=k,fold=f,rho=spearmanr(s0,base).statistic,p95_diff=sum((ec(s0)>=.95)!=(base>=.95)),model=meta['model'],gene=meta['gene_condition']))
   add('M1',s0,b.score,s0,len(meta['training_participants']))
   add('oldHead_newZ',oldscore(znew.astype('f')),b.score,s0,len(meta['training_participants']))
   a=t.frame_for(bundle,task,set(t.FORMAL_COHORTS)-{f});test=t.frame_for(bundle,task,{f}).set_index('GSM').loc[g.GSM[te]].reset_index()
   weights,_=t.gene_weights(t.binary_gene_statistics(bundle,a,t.SEED),meta['gene_condition'],task)
   def fit(name,x,y0,ids,xt,z,C):
    sc=StandardScaler().fit(x);w=1/pd.Series(ids).groupby(ids).transform('size').values
    lr=LogisticRegression(C=C,solver='liblinear',max_iter=1000,random_state=20260727).fit(sc.transform(x),y0,sample_weight=w)
    beta=lr.coef_[0]/sc.scale_;inter=lr.intercept_[0]-sc.mean_@beta
    coef[name+k+f]=np.r_[beta,inter];add(name,z@beta+inter,xt@beta+inter,s0,len(set(ids)))
   for name,ww in [('M1_head',weights),('M1_noWeight',np.ones_like(weights))]:
    mean=bulk.loc[a.GSM].values.astype('f').mean(0)
    x=t.latent_features(bundle,net,a,ww,mean);xt=t.latent_features(bundle,net,test,ww,mean)
    fit(name,x,a.y_true.values,a.participant_id.values,xt,zold,.1)
   def enc(module,scale):
    with torch.no_grad():return module(torch.tensor(bulk.loc[g.GSM].values*scale,dtype=torch.float32),'bulk').numpy().astype(float)
   for al in ['old','pool','loco']:
    if al=='old':mod=net
    else:
     ck=P/f/'alignment.pt' if al=='loco' else Path('../../gm_validation/02_homologous_alignment/alignment.pt')
     mod=t.PseudobulkAlignmentModel(16930,256,32,.1);mod.load_state_dict(load(ck)['model_state']);mod.eval()
    for ln in [0,1]:
     x=enc(mod,np.log(2) if ln else 1.)
     for c in [.1,.001]:
      for zn,z in enumerate([zold,znew]):
       name=al+str(ln)+str(int(c==.001))+str(zn)
       fit(name,x[tr],g[lab].values[tr],g.participant_id.values[tr],x[te],z,c)
   for h in ['raw','adj']:
    w=W[f+k+h];add('M5' if h=='raw' else 'M6',znew@w[:-1]+w[-1],x[te]@w[:-1]+w[-1],s0,len(set(g.participant_id[tr])))
   print('err',max(abs(coef['loco111'+k+f]-W[f+k+'raw'])),flush=True)
 save(rows,'auc');save(qa,'old_check');np.savez('coef.npz',**coef)
 np.savez('scores.npz',**{name+k:np.stack(arr) for name,d in ss.items() for k,arr in d.items()})
