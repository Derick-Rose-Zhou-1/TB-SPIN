from common import *
import h5py
from scipy.sparse import csr_matrix
f=h5py.File(next((rel/'PROVENANCE/SHARED_INPUT_CACHE/00_INPUTS_LOCKED/single_cell').glob('*fullgenes.h5ad')))
ob=f['obs'];idx=pd.Index(ob[ob.attrs['_index']].asstr()[:]).get_indexer(m.cell_id)
assert idx.min()>=0 and len(np.unique(idx))==len(m)
gt=pd.read_table(rel/'RESULTS/CORE/01_SHARED_GENE_LIST.tsv')
gi=gt.single_cell_source_columns.to_numpy(int)
z=f['layers/counts'];ptr=z['indptr'][:]
I=np.load('inputs.npz');cal=np.load('cal.npz');raw=I['raw'];co={};top=[]
def add(name,X,y,w):
 pos=w*(y==1);neg=w*(y==0)
 c=pos/pos.sum(1,keepdims=True)-neg/neg.sum(1,keepdims=True)
 sd=X[w[0]>0].std(0);sd[sd<1e-7]=np.inf
 for lab,cc in [('raw',c[0]),('adj',c[0]-c[1:].mean(0))]:
  eff=cc@X/sd
  co[name+'_'+lab]=eff/sd
  a=np.argsort(eff);b=np.zeros(len(eff));b[a[:25]]=-1;b[a[-25:]]=1
  co[name+'_'+lab+'50']=b/25
  for j in np.flatnonzero(b):top.append([name,lab,gt.gene_symbol[j],eff[j],b[j]])
add('poolD',I['dr'],np.vstack([I['dy'],I['dy0']]),np.tile(I['dw'],(2001,1)))
for tag in ['pool','GSE79362','GSE94438']:
 mask=(u.cohort!=tag).values;g=u[mask].reset_index(drop=True)
 for j,k in enumerate(tasks):
  yy=np.vstack([Y[mask,j],cal[tag+'_labels'][:,:,j]])
  add(tag+k,raw[mask],yy,weights(g,yy))
save(pd.DataFrame(top,columns=['model','contrast','gene','effect','sign']),'direct_DE_genes')
np.savez('de.npz',**co)
W=np.stack(list(co.values()),1);n=len(ptr)-1;out=np.zeros((n,len(co)));umi=np.zeros(n)
for i in range(0,n,5000):
 j=min(i+5000,n);a,b=ptr[i],ptr[j]
 C=csr_matrix((z['data'][a:b].astype(float),z['indices'][a:b],ptr[i:j+1]-a),shape=(j-i,z.attrs['shape'][1]))
 umi[i:j]=C.sum(axis=1).A1
 C=C.multiply((1e6/np.maximum(umi[i:j],1))[:,None]).tocsr();C.data=np.log1p(C.data)
 out[i:j]=C[:,gi]@W
 if i%25000==0:print(i)
np.savez('cells.npz',umi=umi[idx],**dict(zip(co,out[idx].T)))

