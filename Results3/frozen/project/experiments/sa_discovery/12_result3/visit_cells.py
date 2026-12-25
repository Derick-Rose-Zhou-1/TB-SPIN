from base import *
m=load(V/'atlas_scores').iloc[:,:4];Z=np.load(V/'Z.npy');W=dict(np.load('heads.npz'));W.update(np.load('visit.npz'))
o=pd.read_parquet(next((R/'CELL_PROJECTION').glob('18*/05*/*parquet'))).set_index('cell_id').loc[m.cell_id].reset_index()
ref=pd.read_parquet(next((R/'CELL_PROJECTION').glob('18*/01*/*parquet')))
r=m.cell_id.isin(ref.cell_id);assert r.sum()==4500 and (m.participant_id==o.participant_id).all()
m['lineage']=o.lineage;m['ref']=r
def ec(x):
 a=np.sort(x[r]);return (np.searchsorted(a,x)+np.searchsorted(a,x,'right'))/9000
def J(a,b):return (a&b).sum()/(a|b).sum()
rows=[];pairs=[];lin=[]
for h in ['raw','adj']:
 for k,old in zip(['Cox'],['Cox']):
  u=[]
  for f in folds:
   b=W[f+k+h];s=Z@b[:-1]+b[-1];m[f+k+h]=s;u.append(ec(s))
  name=k+h;v=ec(np.mean(u,0));m['U'+name]=v;m[name]=a=v>=.95
  fr=m.groupby(['disease_group','participant_id'])[name].mean()
  rows.append(dict(mode=h,task=k,n=a.sum(),LTBI=fr.LTBI.median(),ATB=fr.ATB.median(),foldR=spearmanr(m[folds[0]+name],m[folds[1]+name]).statistic,foldJ=J(u[0]>=.95,u[1]>=.95),both=sum((u[0]>=.95)&(u[1]>=.95)),oldJ=J(a,o['TB_STATE_HIGH_'+old]) if old else None))
save(rows,'visit_risk');m.to_parquet('visit_cells.parquet')
