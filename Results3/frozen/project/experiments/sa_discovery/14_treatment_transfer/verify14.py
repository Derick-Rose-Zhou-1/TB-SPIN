from compare14 import *
import torch,hashlib,sys
from pathlib import Path
from sklearn.metrics import roc_auc_score
from importlib.metadata import version
sys.path.insert(0,'../../../FINAL_RELEASE/CODE/V126_PRODUCTION/modelling/canonical')
from tbstate_v12_models import PseudobulkAlignmentModel
V=Path('../06_treatment_singlecell_mapping/verified');P=Path('../../gm_validation/03_submission_package')
X=pd.read_pickle('../13_progression_treatment/X.pkl').loc[d.biological_sample_key]
assert list(X.columns)==pd.read_table('../../../FINAL_RELEASE/RESULTS/CORE/01_SHARED_GENE_LIST.tsv').gene_symbol.tolist()
net=PseudobulkAlignmentModel(16930,256,32,.1).eval()
checks=[]
for k in ['GSE79362','GSE94438']:
 w=torch.load(P/k/'alignment.pt',map_location='cpu',weights_only=False)
 assert not set(d.sample_id)&set(w['training_gsms'])
 assert not w['outer_heldout_expression_used'] and not w['outer_heldout_outcomes_used']
 net.load_state_dict(w['model_state'])
 with torch.no_grad():z=net(torch.tensor(X.values,dtype=torch.float32),'bulk').numpy().astype(float)
 h=pd.read_csv(P/k/'heads.csv').set_index('model').loc['P365']
 err=max(abs(z@h.iloc[2:].values+h.intercept-d[k]))
 assert err<1e-5
 checks.append(dict(fold=k,error=err,overlap=0,rows=len(X)))
save(checks,'checkpoint')
for r in pd.read_csv('transfer.csv').itertuples():
 g=d[(d.study==r.study)&(~d.HC)].pivot(index='person',columns='month',values=r.k)[[0,r.t]].dropna()
 assert sum(g[0]>g[r.t])==r.down and r.n==len(g)
 assert abs(roc_auc_score(np.repeat([1,0],len(g)),g.to_numpy().T.ravel())-r.auc)<1e-9
a=pd.read_csv('individual.csv')
for r in pd.read_csv('endpoints.csv').itertuples():
 g=a[(a.study==r.study)&(a.k==r.k)&a.outcome.isin([r.event,{'UK':'negative','Brazil':'Cure','TANDEM':'Good','Gambia':'Cure'}[r.study]])].dropna(subset=[r.var])
 assert np.isclose(roc_auc_score(g.outcome==r.event,g[r.var]),r.auc)
assert len(a)==len(a.drop_duplicates(['study','person','k']))
f=[Path('../13_progression_treatment/X.pkl'),V/'clinical_scores.csv',V/'clinical_2x2.csv',Path('../04_treatment_discordance/tables/observations.csv'),Path('../../../FINAL_RELEASE/RESULTS/CORE/01_SHARED_BULK_LOG2CPM.joblib')]
for k in ['GSE79362','GSE94438']:f.extend([P/k/j for j in ['alignment.pt','heads.csv','landmarks.csv','counts.csv']])
save([dict(file=str(x),sha256=hashlib.sha256(x.read_bytes()).hexdigest()) for x in f],'inputs')
save([dict(pkg=k,version=version(k)) for k in ['pandas','numpy','scipy','statsmodels','torch','scikit-learn']],'versions')
print(checks,'AUC OK')
