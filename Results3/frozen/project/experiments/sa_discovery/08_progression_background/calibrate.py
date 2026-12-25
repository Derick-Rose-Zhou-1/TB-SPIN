from common import *
import torch,joblib,sys
sys.path.insert(0,str(rel/'CODE/V126_PRODUCTION/modelling/canonical'))
from tbstate_v12_models import PseudobulkAlignmentModel
net=PseudobulkAlignmentModel(16930,256,32,.1).eval()
bulk=joblib.load(rel/'RESULTS/CORE/01_SHARED_BULK_LOG2CPM.joblib')
gt=pd.read_table(rel/'RESULTS/CORE/01_SHARED_GENE_LIST.tsv').gene_symbol
raw=bulk.loc[u.GSM,gt].values*np.log(2)
def align(path,x):
 w=torch.load(path,map_location='cpu',weights_only=False)
 net.load_state_dict(w['model_state'])
 with torch.no_grad():return net(torch.tensor(x,dtype=torch.float32),'bulk').numpy().astype(float)
q={};rows=[]
for z,tag in enumerate(['pool','GSE79362','GSE94438']):
 mask=(u.cohort!=tag).values
 if tag=='pool':continue
 else:
  w=torch.load(p/tag/'alignment.pt',map_location='cpu',weights_only=False)
  assert not set(u.loc[~mask,'GSM'])&set(w['training_gsms'])
  x=align(p/tag/'alignment.pt',raw)
 q[tag]=x
 g=u.loc[mask].reset_index(drop=True);y=Y[mask]
 labels=shuffle(g,y,2000,20261011+z);q[tag+'_labels']=labels
 for j,k in enumerate(tasks):
  yy=np.vstack([y[:,j],labels[:,:,j]])
  wt=weights(g,yy)
  M=train(x[mask],yy,wt)
  q[tag+k]=M
  ref=H if z==0 else read(p/tag/'heads.csv')
  b=ref.query('model==@k and permutation==0').iloc[0,3:].to_numpy(float)
  rows.append(dict(fold=tag,task=k,n_train=g.participant_id.nunique(),max_err=max(abs(b-M[0,:-1]))))
  print(rows[-1],flush=True)
save(rows,'fit_qc');np.savez('cal.npz',**q)
