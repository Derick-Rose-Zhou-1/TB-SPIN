from pathlib import Path
import sys,importlib.util,hashlib,json
import numpy as np,pandas as pd,torch,anndata as ad,joblib
out=Path(__file__).resolve().parent
rel=out.parents[2]/'FINAL_RELEASE'
sys.path.insert(0,str(rel/'CODE/V126_PRODUCTION/modelling/canonical'))
src=rel/'PROVENANCE/ALIGNMENT_AUDIT_20260906/SOURCE_SNAPSHOTS_READ_ONLY/04_build_pseudobulk_alignment.py'
spec=importlib.util.spec_from_file_location('anchors',src)
a=importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)
seed=20260727
ck=rel/'CHECKPOINTS/02_SC_ENCODER_CHECKPOINT.pt'
a.sc_checkpoint=lambda seed:ck
a.DEVICE=torch.device('cuda:0')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
gt=pd.read_csv(rel/'RESULTS/CORE/01_SHARED_GENE_LIST.tsv',sep='\t')
genes=gt.gene_symbol.tolist()
lookup={g:list(map(int,str(j).split(';'))) for g,j in zip(genes,gt.single_cell_source_columns)}
assert len(genes)==16930 and all(len(t)==1 for t in lookup.values())
idx=np.array([lookup[g][0] for g in genes])
assert torch.load(ck,map_location='cpu',weights_only=False)['seed']==seed
print('input',sha(ck),a.DEVICE)
h=ad.read_h5ad(rel/'PROVENANCE/SHARED_INPUT_CACHE/00_INPUTS_LOCKED/single_cell/Tian_PBMC_16986genes_HVG3000_res2_QCclean_fullgenes.h5ad',backed='r')
obs=h.obs[['sample_id_std','group','celltype_major','celltype_fine']].copy()
assert hashlib.sha256('|'.join(h.var_names).encode()).hexdigest()=='4d7d4e34500c5d1dd00e5ea56380dca85ebcae1b0a4bd629521cd53d7b06a433'
counts=h.layers['counts'].tocsr()
h.file.close()
print('matrix',counts.shape)
model=a.load_sc_model(seed).to(a.DEVICE).eval()
with torch.no_grad():
    zs=[]
    for start in range(0,len(obs),1024):
        val=counts[start:start+1024][:,idx].toarray().astype('f')
        zs.append(model.encode(torch.from_numpy(val).to(a.DEVICE))[0].cpu().numpy())
Z=np.vstack(zs)
assert np.isfinite(Z).all()
np.savez('reference.npz',cell=obs.index.to_numpy(str),donor=obs.sample_id_std.to_numpy(str),Z=Z,genes=np.array(genes))
print('encoded',Z.shape)
cs=[];ts=[]
for keys,name in [(['sample_id_std','celltype_major'],'SAMPLE_CELLTYPE'),(['sample_id_std','group'],'SAMPLE_STAGE'),(['sample_id_std','celltype_major','group'],'SAMPLE_CELLTYPE_STAGE')]:
    _,c,t,_=a.aggregate_anchor_family(obs,counts,Z,genes,lookup,keys,name,20)
    cs.append(c);ts.append(t)
_,c,t,_=a.bootstrap_anchors(obs,counts,Z,genes,lookup,20,0.8)
cs.append(c);ts.append(t)
old_buf=np.setbufsize(32768)
pb=a.counts_to_log1p_cpm(np.vstack(cs))
np.setbufsize(old_buf)
targets=np.vstack(ts).astype('f')
print('anchors',list(map(len,cs)),pb.shape)
bulk=joblib.load(rel/'RESULTS/CORE/01_SHARED_BULK_LOG2CPM.joblib')
assert list(bulk.columns)==genes
ep=pd.read_csv(rel/'RESULTS/V126_RUN/02_ENDPOINTS/PARTICIPANT_ENDPOINTS.tsv',sep='\t')
hold='GSE107993_GSE107994_combined'
tr=sorted(set(ep.loc[ep.cohort!=hold,'GSM'])&set(bulk.index))
te=sorted(set(ep.loc[ep.cohort==hold,'GSM'])&set(bulk.index))
assert not set(tr)&set(te)
train=bulk.loc[tr].to_numpy('f')*np.float32(np.log(2))
np.savez('anchors.npz',pb=pb,targets=targets)
payload,hist=a.train_alignment(fold='heldout_'+hold,seed=seed,pseudobulk_expression=pb,pseudobulk_latent=targets,bulk_training_expression=train,training_gsms=tr,heldout_gsms=te,steps=300,batch_size=128)
torch.save(payload,'alignment.pt')
pd.DataFrame(hist).to_csv('alignment_training.csv',index=False)
pd.DataFrame([dict(seed=seed,checkpoint=sha(ck),code=sha(src),alignment=sha(Path('alignment.pt')),training_gsm_hash=payload['training_gsms_sha256'],bulk=len(tr),cells=len(Z),anchors=len(pb),loss=payload['best_training_loss'])]).to_csv('provenance.csv',index=False)
print('TRAIN_OK')
