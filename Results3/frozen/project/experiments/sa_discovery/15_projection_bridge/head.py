from bridge import *
m=init();r=m.ref.values;mo=m.lineage.eq('Monocyte').values
def ec(x):
 a=np.sort(x[r]);return (np.searchsorted(a,x)+np.searchsorted(a,x,'right'))/9000
u=get(A/'02_MODEL_PERCENTILES').set_index('cell_id').loc[m.cell_id]
y=ec(u.filter(like='u12M').mean(axis=1).values)>=.95
z=pd.read_table(R/'CELL_PROJECTION/02_SC_CELL_LATENT.tsv',usecols=['cell_id']+['latent_%02d'%i for i in range(1,33)]).set_index('cell_id').loc[m.cell_id].to_numpy('f')
f=F[1];task='E_6M'
run=R/'RESULTS/V126_RUN'
bulk=joblib.load(R/'RESULTS/CORE/01_SHARED_BULK_LOG2CPM.joblib')
ep=pd.read_table(run/'02_ENDPOINTS/PARTICIPANT_ENDPOINTS.tsv')
bundle=t.DataBundle(run=run,sources={'v125_model_'+f:R/'CHECKPOINTS/FROZEN_OUTER_SOURCE_ARTIFACTS'/('heldout_'+f)/'LOCKED_FINAL_MODEL.pt'},endpoints=ep,bulk=bulk,genes=list(bulk.columns),device=torch.device('cpu'))
a=t.frame_for(bundle,task,set(t.FORMAL_COHORTS)-{f});test=t.frame_for(bundle,task,{f})
o=load(N/'02_RECONSTRUCTED_MODELS'/task/f/'model.pt')
net=t.load_alignment(bundle,f);out=[]
for tuned in [False,True]:
 if tuned:net.load_state_dict(o['alignment'])
 def latent(g):return t.latent_features(bundle,net,g,np.ones(16930,'f'),bulk.loc[a.GSM].values.astype('f').mean(0))
 x=latent(a);xt=latent(test)
 for method in ['mlp','plain','scaled']:
  if method=='mlp':
   h=torch.nn.Sequential(torch.nn.Linear(32,16),torch.nn.GELU(),torch.nn.Linear(16,1));h.load_state_dict(o['head'])
   def pred(z):return expit(h(torch.tensor(z,dtype=torch.float32)).detach().numpy().ravel())
  else:
   sc=StandardScaler(with_mean=method=='scaled',with_std=method=='scaled').fit(x)
   lr=LogisticRegression(C=.1,solver='liblinear',max_iter=1000,random_state=20260727).fit(sc.transform(x),a.y_true,sample_weight=a.participant_metric_weight)
   def pred(z):return lr.decision_function(sc.transform(z))
  v=pred(z)
  for n in [2,3]:
   ins=u.filter(like='u6M').values.T[3-n:].copy();ins[-1]=ec(v)
   b=ec(np.median(ins,axis=0))>=.95
   out.append(dict(tuned=tuned,method=method,N=n,auc=roc_auc_score(test.y_true,pred(xt),sample_weight=test.participant_metric_weight),shared=sum(b&y),mono=sum(b&y&mo),share=mo[b&y].mean()))
save(out,'head');print(pd.DataFrame(out))
