from pathlib import Path
import pandas as pd,numpy as np,h5py,torch,sys,hashlib
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
from collections import Counter
p=Path('../../gm_validation/03_submission_package')
rel=Path('../../../FINAL_RELEASE')
sys.path.insert(0,str(rel/'CODE/V126_PRODUCTION/modelling/canonical'))
from tbstate_v12_models import PseudobulkAlignmentModel
def save(d,k):pd.DataFrame(d).to_csv(''+k+'.csv',index=False)
def read(f):return pd.read_csv(f,low_memory=False)
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
def load(f):return torch.load(f,map_location='cpu',weights_only=False)
ref=p.parent/'02_homologous_alignment'
r=np.load(ref/'reference.npz')
genes=list(r['genes']);assert genes==pd.read_table(rel/'RESULTS/CORE/01_SHARED_GENE_LIST.tsv').gene_symbol.tolist()
encoder=rel/'CHECKPOINTS/02_SC_ENCODER_CHECKPOINT.pt'
b=rel.parent/'inputs'
d=pd.read_pickle(b/'clinical_meta.pkl')
d['site']=np.where(d.study=='GSE181143',np.where(d.person.str.contains('Salvador'),'Brazil','India'),d.person.str.extract('(SUN|UNPAD)')[0])
info=pd.read_table(b/'human.relay.gz',dtype=str,keep_default_na=False)
alias={}
for row in info.itertuples():
 for z in row.Synonyms.split('|'):
  if z!='-':alias.setdefault(z.upper(),set()).add(row.Symbol)
parts=[];cov=[]
with h5py.File(b/'expression.h5') as H:
 for k,v in H.items():
  ids=v['samples'].asstr()[:];i=np.isin(ids,d.index)
  if not i.any():continue
  names=set(v['genes'].asstr()[:]);upper={}
  for z in names:upper.setdefault(z.upper(),set()).add(z)
  sel=[]
  for gene in genes:
   c=upper.get(gene.upper(),set()) or (alias.get(gene.upper(),set())&names)
   sel.append(gene if gene in names else next(iter(c)) if len(c)==1 else None)
  dup=Counter(sel);sel=[a if dup[a]==1 else None for a in sel]
  miss=[g for g,a in zip(genes,sel) if a is None]
  cov.append(dict(block=k,n=sum(i),missing=len(miss),genes=';'.join(miss)))
  d.loc[ids[i],'missing']=len(miss)
  if miss:continue
  x=pd.DataFrame(v['data'][:][i].astype(float),index=ids[i],columns=v['genes'].asstr()[:])
  parts.append(np.log1p(x[sel].div(x.sum(axis=1),axis=0)*1e6).set_axis(genes,axis=1))
save(cov,'coverage')
X=pd.concat(parts)
assert d.missing.notna().all() and np.isfinite(X).all().all() and X.index.is_unique
net=PseudobulkAlignmentModel(16930,256,32,.1).eval()
audit=[];valid=[]
for tag,f in [(k,p/k/'alignment.pt') for k in ['GSE79362','GSE94438']]:
 w=load(f)
 overlap=set(w['training_gsms'])&set(d.sample_id)
 assert not overlap and not w['outer_heldout_expression_used'] and not w['outer_heldout_outcomes_used']
 net.load_state_dict(w['model_state'])
 with torch.no_grad():z=net(torch.tensor(X.values,dtype=torch.float32),'bulk').numpy().astype(float)
 audit.append(dict(model=tag,sha=sha(f),encoder=sha(encoder),n_train=len(w['training_gsms']),overlap=len(overlap)))
 head=read(p/tag/'heads.csv').set_index('model').loc['P365']
 d.loc[X.index,tag]=z@head.iloc[2:].values+head.intercept
X.to_pickle('X.pkl')
d['P365']=d[['GSE79362','GSE94438']].mean(axis=1,skipna=False)
save(d.reset_index(),'../06_treatment_singlecell_mapping/verified/clinical_scores')
