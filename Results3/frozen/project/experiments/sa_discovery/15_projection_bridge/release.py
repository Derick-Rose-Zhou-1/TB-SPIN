from pathlib import Path
import hashlib,pandas as pd,numpy as np,zipfile,sys,importlib.metadata
base=Path.cwd();root=base.parents[2];s=base.parent;g=s.parent/'gm_validation';o=Path('result3_locked');o.mkdir(exist_ok=True)
v=s/'12_result3';t=s/'14_treatment_transfer';b=s/'13_progression_treatment';p=g/'03_submission_package'
def read(path):return pd.read_csv(path)
def export(a,k):a.to_csv(o/(k+'.csv'),index=False)
a=read(v/'fig3a.csv').query("mode=='raw' and test in ['GSE79362','GSE94438']")
z=read('auc.csv').query("stage=='M5'").merge(a,left_on=['heldout','task'],right_on=['test','task'])
assert len(z)==4 and np.allclose(z.auc_x,z.auc_y)
export(a,'A_clinical');export(read(v/'visit_cox.csv').query("mode=='raw' and test in ['GSE79362','GSE94438']"),'B_cox')
export(read(b/'index_tests.csv'),'A_baseline_tests')
export(read('lineages.csv').query("stage in ['M0','M5','M6']"),'C_descriptive')
x=read('new_null_summary.csv');y=read('late_null_summary.csv')
from scipy.stats import false_discovery_control as bh
both=pd.concat([x.assign(windows='180_vs_365'),y.assign(windows='180_vs_late')]);both['q16']=bh(both.p.to_numpy());export(both,'C_specificity')
assert x.query("stage=='M6' and metric=='mono'").observed.iloc[0]==7338
assert y.query("stage=='M6' and metric=='mono'").observed.iloc[0]==6173
d=read('functional_summary.csv').query("stage in ['M0','M5','M6']")
export(d,'D_paired');terms=read('terms.csv.gz');export(terms.query("stage in ['M0','M5','M6'] and control=='within_subtype' and q<0.05"),'D_terms')
genes=read('genes.csv.gz');export(genes.query("stage in ['M0','M5','M6'] and control=='within_subtype' and q<0.05 and abs(effect)>=1"),'D_genes')
assert pd.read_parquet(v/'visit_cells.parquet',columns=['cell_id']).cell_id.equals(pd.read_parquet(v/'cells.parquet',columns=['cell_id']).cell_id)
for k in ['transfer','contrasts','mixed','interactions','prior_check','endpoint_delta','adjusted','endpoints','patterns','published','attrition','coverage','tandem_counts']:export(read(t/(k+'.csv')),'EF_'+k)
for k in ['waterfall','head','stages','order','exchange','heads_swap','window_split','functional_summary','old_check','auc','new_null_summary','late_null_summary']:export(read(k+'.csv'),'audit_'+k)
export(pd.DataFrame([dict(pkg=k,version=importlib.metadata.version(k)) for k in ['scikit-learn','pandas','numpy','torch','scipy','h5py','pyarrow']]),'versions')
