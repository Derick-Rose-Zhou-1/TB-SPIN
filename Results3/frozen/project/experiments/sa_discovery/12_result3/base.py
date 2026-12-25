from pathlib import Path
import pandas as pd,numpy as np,sys
from scipy.stats import spearmanr,wilcoxon,false_discovery_control as bh
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
R=Path('../../../FINAL_RELEASE');run=R/'RESULTS/V126_RUN';P=Path('../../gm_validation/03_submission_package');U=Path('../08_progression_background');V=Path('../06_treatment_singlecell_mapping/verified')
folds=['GSE79362','GSE94438'];third='GSE107993_GSE107994_combined'
tasks=['P180','P365','P180_365']
E=pd.read_table(run/'02_ENDPOINTS/PARTICIPANT_ENDPOINTS.tsv').query('eligible').copy()
pred=pd.read_table(run/'06_OUTER_EVALUATION/V126_OUTER_PREDICTIONS.tsv')
def save(a,name):pd.DataFrame(a).to_csv(name+'.csv',index=False,float_format='%.11g')
def load(f):return pd.read_csv(str(f)+'.csv')
def align(f,x):
 import torch
 sys.path.insert(0,str(R/'CODE/V126_PRODUCTION/modelling/canonical'))
 from tbstate_v12_models import PseudobulkAlignmentModel
 w=torch.load(P/f/'alignment.pt',map_location='cpu',weights_only=False)
 ids=set(w['training_gsms']);assert ids==set(load(P/f/'alignment_manifest').GSM) and not ids&set(E[E.cohort==f].GSM)
 net=PseudobulkAlignmentModel(16930,256,32,.1).eval();net.load_state_dict(w['model_state'])
 with torch.no_grad():return net(torch.tensor(x,dtype=torch.float32),'bulk').numpy().astype(float)
def bootstrap(y,s,ids):
 _,j=np.unique(ids,return_inverse=True);n=j.max()+1
 w=np.vstack([np.ones(n),np.random.default_rng(260912).multinomial(n,[1/n]*n,2000)])[:,j]/np.bincount(j)[j]
 o=s.argsort();first=np.r_[0,np.flatnonzero(np.diff(s[o]))+1]
 a,b=[np.add.reduceat((w*z)[:,o],first,axis=1) for z in [y,1-y]]
 den=a.sum(1)*b.sum(1);ok=den>0
 v=((b.cumsum(1)-b/2)*a).sum(1)[ok]/den[ok]
 assert np.isclose(v[0],roc_auc_score(y,s,sample_weight=w[0]))
 return dict(auc=v[0],lo=np.quantile(v[1:],.025),hi=np.quantile(v[1:],.975),boots=len(v)-1)

