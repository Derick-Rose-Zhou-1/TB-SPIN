from pathlib import Path
import numpy as np,pandas as pd,statsmodels.formula.api as sm
from scipy.stats import fisher_exact,false_discovery_control as bh
from statsmodels.stats.proportion import proportion_confint
import hashlib,gzip,io,shutil
o=Path('verified');f=Path('../04_treatment_discordance');r=f/'raw'
def save(x,k):pd.DataFrame(x).to_csv(o/(k+'.csv'),index=False,float_format='%.12g')
def read(k):return pd.read_csv(f/'tables'/(k+'.csv'))
for j in pd.read_csv(f/'download.csv').itertuples():
 assert hashlib.sha256((r/j.file).read_bytes()).hexdigest()==j.sha256
save(pd.read_csv(f/'download.csv'),'raw_manifest')
train=set(read('training_accessions').accession)
d=pd.read_csv(o/'clinical_scores.csv')
assert not train&set(d.sample_id)
s=d.query("study=='TANDEM'").copy()
s=s[s.P365.notna() & s.outcome.isin(['Good','Poor'])]
s=s[s.person.isin(s[s.month.eq(0)].person)&s.person.isin(s[s.month.gt(0)].person)].copy()
s['bad']=s.outcome.eq('Poor').astype(int)
s['time']=s.month.round(2)
assert not s.duplicated(['person','time']).any()
m=sm.mixedlm('P365 ~ C(time)*bad',s,groups=s.person).fit(reml=True,method='powell')
assert m.converged
ix=[i for i,k in enumerate(m.fe_params.index) if ':bad' in k]
t=m.wald_test(np.eye(len(m.params))[ix],scalar=True)
save([dict(n=s.person.nunique(),obs=len(s),p=t.pvalue,chi2=t.statistic,df=len(ix),variance=m.cov_re.iloc[0,0])],'tandem_lmm')
save(pd.DataFrame(dict(term=m.fe_params.index,estimate=m.fe_params.values,lo=m.conf_int().loc[m.fe_params.index,0].values,hi=m.conf_int().loc[m.fe_params.index,1].values,p=m.pvalues[m.fe_params.index].values)),'tandem_terms')
save(s,'tandem_input')
save(s.groupby(['outcome','time']).P365.agg(['size','mean','std','median']).reset_index(),'tandem_visits')
genes=pd.read_table('../../../FINAL_RELEASE/RESULTS/CORE/01_SHARED_GENE_LIST.tsv').gene_symbol.tolist()
six='IFIT3 LAP3 MX1 IFI44L XAF1 GBP1'.split()
a=pd.read_table(r/'Transformed_Normalised_Data.txt',low_memory=False)
H=pd.read_table(r/'E-MTAB-13605.sdrf.txt')
uk=pd.DataFrame(dict(person='UK:'+H.iloc[:,4].astype(str),outcome=H.iloc[:,12],sample=H.iloc[:,1],CRP=pd.to_numeric(H.iloc[:,7],errors='coerce')))
uk['visit']=uk['sample'].str.split('-').str[2].map({'0':'B','2':'W2','8':'W8','2Y':'Y2'})
def score(x,e,gg):
 v=e.loc[x['sample'],gg].astype(float).set_axis(x.index)
 b=v[x.visit.eq('B')]
 return ((v-b.mean())/b.std()).mean(1,skipna=False)
uk['proxy5']=score(uk,a[a.GeneSymbol.isin(six)].set_index('GeneSymbol')[uk['sample']].apply(pd.to_numeric,errors='coerce').T,six[1:])
b=pd.read_csv(next(r.glob('*_Normalised.csv')))
b['person']='Brazil:'+b.pubid.astype(str);b['outcome']=b.Endpoint.str.replace('Death due to TB or unknown causes','Death',regex=False)
b['visit']=b.Visit.map({'BAS':'B','INT':'M2','END':'EOT','OFF':'OFF'})
keys=[k for k in b if k.endswith('_pnorm')]
assert len(keys)==22 and b.person.nunique()==329 and not b.duplicated(['person','visit']).any()
raw=pd.read_csv(next(r.glob('*RawCt.csv')),nrows=0)
lines=gzip.decompress(next(r.glob('*.txt.gz')).read_bytes()).decode().replace('"','').splitlines()
def field(k):return [v.split(': ',1)[-1] for v in next(l for l in lines if l.startswith(k)).split('\t')[1:]]
g=pd.DataFrame(dict(person=['Gambia:'+i for i in field('!Sample_characteristics_ch1\tpaticipant:')],sample=field('!Sample_geo_accession'),visit=field('!Sample_characteristics_ch1\ttimepoint:'),outcome=field('!Sample_characteristics_ch1\toutcome:')))
assert len(g)==296 and not set(g['sample'])&train
g=g[~g.person.isin(read('gambia_conflict').person)].copy()
g['visit']=g.visit.map({'Baseline':'B','Month_2':'M2','Month_4':'M4','Month_6':'M6','Week_2':'W2'})
e=pd.read_table(io.StringIO('\n'.join(lines[lines.index('!series_matrix_table_begin')+1:lines.index('!series_matrix_table_end')])),index_col=0).T
g['proxy4']=score(g,e,['IFIT3','MX1','XAF1','GBP1'])
cov=[]
for tag,gg in [('UK',set(a.GeneSymbol)),('Gambia',set(e.columns)),('Brazil',set(k.split('.')[0] for k in raw))]:
 cov.append(pd.DataFrame(dict(study=tag,gene=genes,covered=[k in gg for k in genes],panel=[k in six for k in genes])))
cv=pd.concat(cov);save(cv,'platform_genes')
save(cv.groupby('study').covered.agg(['sum','size','mean']).reset_index(),'platform_coverage')
parts=[];results=[]
def add(st,x,k,ref,ends,vis,sub='all'):
 base=x[x.visit=='B'].set_index('person')[k]
 for visit in vis:
  v=x[x.visit==visit][['person','outcome',k]].copy()
  v['baseline']=v.person.map(base)
  v=v.dropna();v['down']=v[k]<v.baseline
  tab(st,k,visit,v,ref,ends,sub)
def tab(st,k,visit,v,ref,ends,sub):
 assert v.person.is_unique
 parts.append(v.rename(columns={k:'score'}).assign(study=st,metric=k,visit=visit,stratum=sub))
 for end in ends:
  data=dict(study=st,metric=k,visit=visit,stratum=sub,reference=ref,adverse=end)
  counts=[]
  for typ,val in [('adverse',end),('reference',ref)]:
   z=v[v.outcome==val];n=len(z);a=int(z.down.sum());counts.append([a,n-a])
   lo,hi=proportion_confint(a,n,method='wilson') if n else (np.nan,np.nan)
   data.update({typ+'_'+key:value for key,value in dict(n=n,down=a,non_down=n-a,rate=a/n if n else np.nan,lo=lo,hi=hi).items()})
  data['p']=fisher_exact(counts).pvalue if min(map(sum,counts))>0 else np.nan
  results.append(data)
s['visit']=s.time.map({0:'B',.46:'W2',2:'M2',6:'M6'})
s['glycemia']=np.where(s.dm=='TB-DM','DM','no_diagnosed_DM')
for tag,x in [('all',s)]+list(s.groupby('glycemia'))+list(s.groupby('dm')):
 add('TANDEM',x,'P365','Good',['Poor'],['W2','M2','M6'],tag)
for k in ['proxy5','CRP']:add('UK',uk,k,'negative',['positive'],['W8'])
joint=uk[uk.visit=='W8'].set_index('person')
delta=joint[['proxy5','CRP']]-uk[uk.visit=='B'].set_index('person')[['proxy5','CRP']].reindex(joint.index)
v=joint[['outcome']].join(delta.dropna(),how='inner').reset_index()
v['down']=(v.proxy5<0)&(v.CRP<0)
tab('UK','both','W8',v,'negative',['positive'],'all')
for k in keys:add('Brazil',b,k,'Cure',['Failure','Recurrence','Death'],['M2','EOT'])
for t in ['M2','EOT']:
 v=b[b.visit==t].set_index('person')
 delta=v[keys]-b[b.visit=='B'].set_index('person')[keys].reindex(v.index)
 z=v[['outcome']].copy();z['available']=delta.count(axis=1)
 z['down']=(delta.lt(0).sum(1)>z.available/2)
 tab('Brazil','majority',t,z[z.available>=11].reset_index(),'Cure',['Failure','Recurrence','Death'],'all')
add('Gambia',g,'proxy4','Cure',['Failure','Relapse'],['W2','M2','M4','M6'])
res=pd.DataFrame(results);res['q']=np.nan
for _,v in res.dropna(subset=['p']).groupby('study'):res.loc[v.index,'q']=bh(v.p)
save(res,'clinical_2x2');save(pd.concat(parts),'clinical_pairs')
print(pd.read_csv(o/'platform_coverage.csv'));print(pd.read_csv(o/'tandem_lmm.csv'))

