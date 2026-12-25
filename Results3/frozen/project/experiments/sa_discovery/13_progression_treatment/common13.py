from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import rankdata,wilcoxon,false_discovery_control as bh,spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
V=Path('../06_treatment_singlecell_mapping/verified');P=Path('../../gm_validation/03_submission_package');U=Path('../08_progression_background')
def read(p):return pd.read_csv(str(p)+'.csv')
def save(a,f):pd.DataFrame(a).to_csv(f+'.csv',index=False,float_format='%.12g')
def test(x):
 return 1 if not np.any(x) else wilcoxon(x).pvalue
F=['GSE181143','TANDEM'];Q=['GSE79362','GSE94438']
ifn=read(next(Path('../../gm_validation').glob('06_*/ifn_union.csv')).with_suffix(''))
six='IFIT3 LAP3 MX1 IFI44L XAF1 GBP1'.split()
def paired_auc(a,ix):
 n=len(a)
 return (rankdata(a[ix].reshape(len(ix),-1),axis=1)[:,::2].mean(1)-(n+1)/2)/n
def adjust(d,by='mode',field='p'):
 d=pd.DataFrame(d)
 d['q']=d.groupby(by)[field].transform(lambda v:bh(v.values))
 return d
