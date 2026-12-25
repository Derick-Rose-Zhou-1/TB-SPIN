from bridge import *
from scipy.stats import false_discovery_control
m=init()
def gpu(x):return torch.as_tensor(x,device='cuda')
r=gpu(np.where(m.ref)[0]);Z=gpu(np.load('../06_treatment_singlecell_mapping/verified/Z.npy').astype(float))
mo=gpu(m.lineage.eq('Monocyte').values)
cal=np.load('../08_progression_background/cal.npz');W=np.load(V/'heads.npz')
def ec(x):
 v=torch.sort(x.index_select(1,r),dim=1).values.contiguous()
 return (torch.searchsorted(v,x,out_int32=True)+torch.searchsorted(v,x,right=True,out_int32=True))
lut=gpu(np.arange(9001)/9000)
G=gpu(pd.get_dummies(m.participant_id,dtype='float32').values)
def test(mode):
 raw=mode=='M5'
 layers=[]
 for k in K:
  B=[]
  for f in F:
   b=cal[f+k][1:]
   B.append(gpu(np.vstack([W[f+k+'raw'],b[1000:]])-(0 if raw else b[:1000].mean(0))))
  layers.append(B)
 out=[]
 for i in range(0,1001,64):
  x=[]
  for B in layers:
   z=ec(sum(lut[ec(b[i:i+64,:32].contiguous()@Z.T)] for b in B)/2)>=8550
   x.append(z)
  v=x[0]&x[1];j=v&mo;d=v.float()@G;u=j.float()@G
  out.append(torch.stack([v.sum(1),j.sum(1),j.sum(1)/v.sum(1).double(),torch.nanquantile(u/d,.5,dim=1),(d>0).sum(1)],1).cpu().numpy())
 return pd.DataFrame(np.vstack(out),columns=['shared','mono','share','median','donors']).assign(stage=mode,perm=np.arange(1001))
out=pd.concat([test(k) for k in ['M5','M6']]);save(out,'null')
rows=[]
for tag,a in out.groupby('stage'):
 for var in ['share','median','shared','mono']:
  x=a[var].values;v=x[1:];v=v[np.isfinite(v)]
  rows.append(dict(stage=tag,metric=var,observed=x[0],n=len(v),null=np.median(v),lo=np.quantile(v,.025),hi=np.quantile(v,.975),p=min(1,2*(1+min(sum(v>=x[0]),sum(v<=x[0])))/(len(v)+1))))
z=pd.DataFrame(rows);z['q']=false_discovery_control(z.p.values);save(z,'null_summary');print(z.to_string(index=False))
