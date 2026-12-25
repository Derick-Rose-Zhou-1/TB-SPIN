from bridge import *
from scipy.stats import rankdata
m=init();r=m.ref.values;mo=m.lineage.eq('Monocyte').values;u=get(A/'02_MODEL_PERCENTILES').set_index('cell_id').loc[m.cell_id]
S=np.load('scores.npz');scores={};rows=[];don=[];lab={};detail=[]
def ec(x):
 a=np.sort(x[r]);return (np.searchsorted(a,x)+np.searchsorted(a,x,'right'))/9000
def J(x,y):return (x&y).sum()/(x|y).sum()
for name in ['M0','M1exact']+list(pd.read_csv('auc.csv').stage.unique()):
 labels=[];row=dict(stage=name)
 for j,k in enumerate(K):
  old=m[['6M','12M'][j]].values
  if name in ['M0','M1exact']:
   z=u.filter(like=['u6M','u12M'][j]).values.T
   if name=='M1exact':z=z[-2:]
  else:z=np.array([ec(y) for y in S[name+k]])
  v=ec(np.median(z,axis=0))
  if name=='M0':assert np.array_equal(v>=.95,old)
  if name in ['M5','M6']:assert np.array_equal(v>=.95,m[k+('raw' if name=='M5' else 'adj')])
  scores[name+k]=v;lab[name+k]=v>=.95;labels.append(v)
  row.update({k+'foldJ':J(z[-1]>=.95,z[-2]>=.95),k+'foldR':spearmanr(*z[-2:]).statistic,k+'oldJ':J(v>=.95,old)})
 a,b=labels
 for cut in [.9,.95,.975]:
  x=a>=cut;y=b>=cut;both=x&y
  q=pd.DataFrame({'mo':mo,'hit':both,'mh':mo&both,'person':m.participant_id,'group':m.disease_group}).groupby(['person','group']).agg(n=('mo','size'),nmo=('mo','sum'),shared=('hit','sum'),mono=('mh','sum')).reset_index()
  q['share']=q.mono/q.shared;q['base']=q.nmo/q.n
  don.append(q.assign(stage=name,cut=cut))
  rest=(both.sum()-q.shared).replace(0,np.nan)
  loo=((both&mo).sum()-q.mono)/rest
  rows.append(dict(**row,cut=cut,n180=x.sum(),n365=y.sum(),both=both.sum(),mono=(both&mo).sum(),share=mo[both].mean(),J=J(x,y),donor_median=q.share.median(),above=sum(q.share>q.base),defined=q.share.count(),looMin=loo.min(),looMax=loo.max()))
 for a0,flag in [('shared',lab[name+'P180']&lab[name+'P365']),('180',lab[name+'P180']&~lab[name+'P365']),('365',~lab[name+'P180']&lab[name+'P365'])]:
  for k,n in m.lineage[flag].value_counts().items():detail.append(dict(stage=name,subset=a0,lineage=k,n=n,share=n/flag.sum()))
save(rows,'stages');save(pd.concat(don),'donor');save(detail,'lineages')
np.savez_compressed('high.npz',**lab);np.savez('consensus.npz',**scores)
a=pd.DataFrame(rows);print(a[a.cut==.95][['stage','n180','n365','both','mono','share','donor_median','above','P180foldJ','P365foldJ']].round(3).to_string(index=False))
