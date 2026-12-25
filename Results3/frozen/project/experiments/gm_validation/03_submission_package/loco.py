"""01c fixed parameters. Run in the verdict folder."""
import sys,torch,joblib,hashlib
from pathlib import Path
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
work=Path(__file__).resolve().parent
rel=work.parents[2]/'FINAL_RELEASE'
sys.path.insert(0,str(rel/'CODE/V126_PRODUCTION/modelling/canonical'))
from tbstate_v12_models import PseudobulkAlignmentModel
assets=work.parent/'02_homologous_alignment'
dest=sys.argv[1]
assert dest in ('GSE79362','GSE94438')
source='GSE94438' if dest=='GSE79362' else 'GSE79362'
out=work/dest
out.mkdir(exist_ok=True)
import numpy as np,pandas as pd,scipy,sklearn
from scipy.special import ndtr
from scipy.stats import rankdata,wilcoxon,false_discovery_control
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from itertools import combinations
import warnings
warnings.filterwarnings('ignore',category=FutureWarning)

nperm=50
rng=np.random.default_rng(20260727)
def save(df,name):
    df.to_csv(out/(name+'.csv'),index=False,float_format='%.12g')
def read(f,**kw):return pd.read_csv(f,sep='\t',**kw)


import importlib.util
src=rel/'PROVENANCE/ALIGNMENT_AUDIT_20260906/SOURCE_SNAPSHOTS_READ_ONLY/04_build_pseudobulk_alignment.py'
spec=importlib.util.spec_from_file_location('anchors',src)
a=importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)
seed=20260727
ck=rel/'CHECKPOINTS/02_SC_ENCODER_CHECKPOINT.pt'
a.sc_checkpoint=lambda seed:ck
a.DEVICE=torch.device('cuda:0')
r=np.load(assets/'reference.npz')
genes=list(r['genes'])
anchor=np.load(assets/'anchors.npz')
assert hashlib.sha256(ck.read_bytes()).hexdigest()==pd.read_csv(assets/'provenance.csv').checkpoint.iloc[0]
gt=read(rel/'RESULTS/CORE/01_SHARED_GENE_LIST.tsv')
assert genes==gt.gene_symbol.tolist()
ep=read(rel/'RESULTS/V126_RUN/02_ENDPOINTS/PARTICIPANT_ENDPOINTS.tsv')
bulk=joblib.load(rel/'RESULTS/CORE/01_SHARED_BULK_LOG2CPM.joblib')
assert list(bulk.columns)==genes
tr_g=sorted(set(ep.loc[ep.cohort==source,'GSM'])&set(bulk.index))
te_g=sorted(set(ep.loc[ep.cohort==dest,'GSM']))
assert not set(tr_g)&set(te_g)
train=bulk.loc[tr_g,genes].to_numpy('f')*np.float32(np.log(2))
payload,hist=a.train_alignment(fold='heldout_'+dest,seed=seed,pseudobulk_expression=anchor['pb'],pseudobulk_latent=anchor['targets'],bulk_training_expression=train,training_gsms=tr_g,heldout_gsms=te_g,steps=300,batch_size=128)
assert set(payload['training_gsms'])==set(tr_g)
torch.save(payload,out/'alignment.pt')
save(pd.DataFrame(hist),'training')
save(pd.DataFrame(dict(GSM=tr_g,source=source)),'alignment_manifest')
net=PseudobulkAlignmentModel(16930,256,32,0.1)
net.load_state_dict(payload['model_state'])
net.eval().cuda()
def align(x,domain='bulk'):
    with torch.inference_mode():
        return net(torch.tensor(x,dtype=torch.float32,device='cuda'),domain).cpu().numpy().astype(float)
r=np.load(assets/'reference.npz')
genes=list(r['genes'])
A=rel/'CELL_PROJECTION/18_FINAL_RISK_CELL_LOCK_V4/05_FINAL_LABELS'
m=pd.read_parquet(A/'TB_STATE_FORMAL_RISK_CELLS_V126.parquet',columns=['cell_id','participant_id','disease_group','subtype'])
ix=pd.Index(r['cell']).get_indexer(m.cell_id)
assert len(ix)==214402 and min(ix)>=0 and m.cell_id.is_unique and (r['donor'][ix]==m.participant_id).all()
Z=r['Z'][ix].astype('d')
assert Z.shape==(214402,32) and np.isfinite(Z).all()
# RNA-seq only. Keep complete cohorts apart for positive control.

F=rel.parent/'inputs/disease'
parts=[]
for ds,arm in [('GSE101705','A'),('GSE89403','A'),('GSE107994','B'),('GSE193777','B')]:
    a=read(F/(ds+'.metadata.tsv')).query("clinical_state in ['ATB','LTBI','HC']").copy()
    x=read(F/(ds+'.expression.tsv.gz'),index_col=0)
    x=x.groupby(level=0).mean().loc[genes,a.sample_id].T
    assert x.shape==(len(a),16930) and np.isfinite(x.values).all()
    a=a[['sample_id','clinical_state','geo_accession','gsm_members']].assign(cohort=ds,arm=arm)
    parts.append((a,align(x.values*np.log(2))))
d=pd.concat([a for a,x in parts],ignore_index=True)
xd=np.vstack([x for a,x in parts])
assert d.sample_id.is_unique
save(d,'disease_samples')
p=read(rel/'RESULTS/V126_RUN/02_ENDPOINTS'/'PARTICIPANT_ENDPOINTS.tsv')
def endpoint(k):
    return p[(p.endpoint==k)&p.cohort.isin(['GSE79362','GSE94438'])&p.eligible].copy()
u=endpoint('E_6M').sort_values(['cohort','participant_id','visit_number','GSM']).reset_index(drop=True)
v=endpoint('E_12M')
assert set(v.GSM)<=set(u.GSM) and u.GSM.is_unique and v.GSM.is_unique
assert not set(te_g)&set(','.join(d.gsm_members).split(','))
assert not set(u.GSM)&set(','.join(d.gsm_members).split(','))
u['y365']=u.GSM.map(v.set_index('GSM').y_true).fillna(-1).astype(int)
assert (u.y_true<=u.y365.clip(lower=0)).all()
assert np.array_equal(u.y_true,u.days_to_diagnosis.between(0,180,inclusive='right').astype(int))
assert np.array_equal(v.y_true,v.days_to_diagnosis.between(0,365,inclusive='right').astype(int))


trainmask=(u.cohort==source).values
assert set(u.GSM[trainmask])<=set(tr_g)
xp=np.full((len(u),32),np.nan)
xp[trainmask]=align(bulk.loc[u.GSM[trainmask],genes].values.astype(float)*np.log(2))
u['late']=np.where(u.y_true==1,-1,u.y365)
save(u[['cohort','participant_id','GSM','visit_number','days_to_diagnosis','y_true','y365','late']],'landmarks')
blocks={}
for pid,g in u.groupby('participant_id'):
    blocks.setdefault((g.cohort.iloc[0],tuple(g.y365>=0)),[]).append(g.index.to_numpy())
coef=[];counts=[];audit=[]
def fit(name,x,y,ids,b):
    ok=y>=0
    y=y[ok];ids=ids[ok];x=x[ok]
    w=1/pd.Series(ids).groupby(ids).transform('size').values

    ds=(d.cohort.values[np.isin(d.sample_id,ids)] if name.startswith('D') else np.array([i.split('::')[0] for i in ids]))
    assert len(ds)==len(ids)
    w=w/pd.Series(w).groupby(ds).transform('sum').values*len(set(ids))/len(set(ds))
    assert np.isclose(w.sum(),len(set(ids)))
    sc=StandardScaler().fit(x)
    lr=LogisticRegression(C=.001,solver='liblinear',max_iter=1000,random_state=20260727)
    lr.fit(sc.transform(x),y,sample_weight=w)
    assert lr.n_iter_[0]<1000 and set(y)=={0,1}
    beta=lr.coef_[0]/sc.scale_
    intercept=lr.intercept_[0]-beta@sc.mean_
    coef.append([b,name,intercept,*beta])
    counts.append([b,name,len(y),len(set(ids)),int(y.sum()),len(set(ids[y==1]))])
    return np.r_[beta,intercept]
labels=u[['y_true','y365','late']].values


assert np.array_equal(u.cohort,u.participant_id.str.split('::').str[0])
assert len(d)==297 and len(u)==565
L=np.c_[Z,np.ones(len(m))]
B=np.c_[xp,np.ones(len(xp))]
ab=['GSE79362','GSE94438']
def disease(exclude):
    mask=(d.cohort!='GSE107994').values if exclude else np.ones(len(d),bool)
    return fit('D3' if exclude else 'D',xd[mask],(d.clinical_state=='ATB').astype(int).values[mask],d.sample_id.values[mask],0)
D=disease(False)
rng2=np.random.default_rng(20260727)
transfer=[];within=[];preds=[];aucs=[]
def weights(ids):
    return 1/pd.Series(ids).groupby(ids).transform('size').values
def evaluate(task,source,dest,tr,te,design,truth,ph,dh):
    h=np.column_stack([dh,ph])
    train=B[tr]@h
    w=weights(u.participant_id.values[tr])
    mu=np.average(train,weights=w,axis=0)
    sd=np.average((train-mu)**2,weights=w,axis=0)**.5
    score=(design@h-mu)/sd
    score=np.c_[score,score.mean(1)]
    ids=te.participant_id.values
    y=np.asarray(truth,dtype=int)
    wt=weights(ids)
    ids0,ix=np.unique(ids,return_inverse=True)
    n=len(ids0)
    r=rng2.multinomial(n,np.ones(n)/n,2000)
    Wt=np.vstack([wt,r[:,ix]*wt])
    # Weighted concordance with half credit for ties; resample participants jointly.
    def auc(x):
        _,rank=np.unique(x,return_inverse=True)
        order=np.argsort(rank)
        first=np.r_[0,np.flatnonzero(np.diff(rank[order]))+1]
        pos=np.add.reduceat((Wt*y)[:,order],first,axis=1)
        neg=np.add.reduceat((Wt*(1-y))[:,order],first,axis=1)
        denom=pos.sum(1)*neg.sum(1)
        num=(pos*(np.cumsum(neg,axis=1)-.5*neg)).sum(1)
        ans=np.divide(num,denom,out=np.full(len(num),np.nan),where=denom>0)
        assert np.isclose(ans[0],roc_auc_score(y,x,sample_weight=wt))
        return ans
    a,b,c=map(auc,score.T)
    row=dict(task=task,train=source,test=dest,n=n,samples=len(ids),events=len(set(ids[y==1])),positive_samples=sum(y),valid_boot=int(np.isfinite(a[1:]).sum()))
    for key,val in zip(['D','P','joint','gain_P','gain_D'],[a,b,c,c-b,c-a]):
        row[key]=val[0]
        row[key+'_lo'],row[key+'_hi']=np.nanquantile(val[1:],[.025,.975])
    aucs.append(row)
    preds.append(te[['GSM','participant_id']].assign(task=task,train=source,test=dest,y=y,weight=wt,D=score[:,0],P=score[:,1],joint=score[:,2]))

ks=['P180','P365','P180_365']
heads=[]
for j,name in enumerate(ks):
    tr=trainmask&(labels[:,j]>=0)
    heads.append(fit(name,xp[tr],labels[tr,j],u.participant_id.values[tr],0))
save(pd.DataFrame(coef,columns=['permutation','model','intercept']+['latent_'+str(i+1) for i in range(32)]),'heads')
save(pd.DataFrame(counts,columns=['permutation','model','samples','ids','positive_samples','positive_ids']),'counts')
np.save(out/'cell.npy',L@np.array([D]+heads).T)
B[~trainmask,:-1]=align(bulk.loc[u.GSM[~trainmask],genes].values.astype(float)*np.log(2))
for j,name in enumerate(ks):
    tr=trainmask&(labels[:,j]>=0)
    test=(~trainmask)&(labels[:,j]>=0)
    evaluate(name,source,dest,tr,u[test],B[test],labels[test,j],heads[j],D)
save(pd.DataFrame(aucs),'auc')
save(pd.concat(preds),'predictions')
print('LOCO_OK',source,dest,len(tr_g),len(te_g))

