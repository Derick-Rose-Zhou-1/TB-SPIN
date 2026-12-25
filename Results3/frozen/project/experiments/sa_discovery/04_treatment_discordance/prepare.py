from pathlib import Path
import hashlib,re,gzip,io,os
import numpy as np,pandas as pd
d=Path(__file__).resolve().parent
os.chdir(d)
r=d/'raw';o=d/'tables';o.mkdir(exist_ok=True)
def save(x,name):pd.DataFrame(x).to_csv(o/(name+'.csv'),index=False)
def read(f):return pd.read_csv(f,low_memory=False)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
for t in read('download.csv').itertuples():
 f=r/t.file
 if f.name.startswith('Transformed') and (r/'uk_verified.txt').exists():f=r/'uk_verified.txt'
 assert sha(f)==t.sha256,t.file
data=[];cov=[]
train=set(read(o/'training_accessions.csv').accession)
def check(st,fr,rows,scope,old=None):
 for row in rows:assert not train.intersection(re.findall(r'(?:GSM|[SED]RR)[0-9]+',row))
genes='IFIT3 LAP3 MX1 IFI44L XAF1 GBP1'.split()
def cover(st,gg):
 cov.extend(dict(study=st,gene=g,present=g in gg) for g in genes)
def add(fr,keys):
 assert not fr.duplicated(['person','month']).any()
 for k in keys:
  v=fr[['study','person','sample','month','outcome','site','dm',k]].rename(columns={k:'value'}).copy()
  v['score']=k
  data.append(v)
def proxy(expr,fr,st,kk):
 cover(st,expr.columns)
 assert set(genes)&set(expr.columns)==set(kk)
 v=expr.loc[fr['sample'],kk].astype(float).copy()
 v.index=fr.index
 base=v.loc[fr.month.eq(0)]
 return ((v-base.mean())/base.std()).mean(axis=1,skipna=False)
# UK
m=pd.read_table(r/'E-MTAB-13605.sdrf.txt')
uk=pd.DataFrame(dict(study='UK',person='UK:'+m.iloc[:,4].astype(str),sample=m.iloc[:,1],site='UK',dm='NA',outcome=m.iloc[:,12],CRP=pd.to_numeric(m.iloc[:,7],errors='coerce')))
uk['month']=uk['sample'].str.split('-').str[2].map({'0':0,'2':14/30.4375,'8':56/30.4375,'2Y':24})
assert uk.month.notna().all() and sum(uk.month==24)==31
ex=pd.read_table(r/('uk_verified.txt' if (r/'uk_verified.txt').exists() else 'Transformed_Normalised_Data.txt'),low_memory=False)
ex=ex[ex.GeneSymbol.isin(genes)].set_index('GeneSymbol')[uk['sample'].tolist()].apply(pd.to_numeric,errors='coerce').groupby(level=0).median().T
uk['proxy5']=proxy(ex,uk,'UK',genes[1:])
check('UK',uk,m.astype(str).agg(' '.join,axis=1),'local aliases only; no common public person key')
add(uk,['proxy5','CRP'])
# Gambia
lines=gzip.decompress((r/'GSE295312_series_matrix.txt.gz').read_bytes()).decode().replace('"','').splitlines()
def field(key):return [v.split(': ',1)[-1] for v in next(l for l in lines if l.startswith(key)).split('\t')[1:]]
g=pd.DataFrame(dict(study='Gambia',person=['Gambia:'+i for i in field('!Sample_characteristics_ch1\tpaticipant:')],sample=field('!Sample_geo_accession'),visit=field('!Sample_characteristics_ch1\ttimepoint:'),outcome=field('!Sample_characteristics_ch1\toutcome:'),site='Gambia',dm='NA'))
g['month']=g.visit.map({'Baseline':0,'Week_2':14/30.4375,'Month_2':2,'Month_4':4,'Month_6':6})
assert not g.month.isna().any()
check('Gambia',g,[' '.join(l.split('\t')[j+1] for l in lines if l.startswith('!Sample_') and len(l.split('\t'))==len(g)+1) for j in range(len(g))],'GSM and listed aliases')
bad=g.duplicated(['person','month'],False)|g.groupby('person').outcome.transform('nunique').gt(1)
save(g[bad],'gambia_conflict')
g=g[~bad].copy()
e=pd.read_csv(io.StringIO('\n'.join(lines[lines.index('!series_matrix_table_begin')+1:lines.index('!series_matrix_table_end')])),sep='\t',index_col=0).T
g['proxy4']=proxy(e,g,'Gambia',['IFIT3','MX1','XAF1','GBP1'])
add(g,['proxy4'])
# Brazil
b=read(next(r.glob('*_Normalised.csv')))
b['study']='Brazil';b['person']='Brazil:'+b.pubid.astype(str);b['sample']=b.person+'_'+b.Visit
b['month']=b.Visit.map({'BAS':0,'INT':2,'END':6,'OFF':99})
b['site']='Brazil';b['dm']='NA';b['outcome']=b.Endpoint.str.replace('Death due to TB or unknown causes','Death',regex=False)
keys=[k for k in b if k.endswith('_pnorm')]
assert len(keys)==22
cover('Brazil',[k.split('.')[0] for k in read(next(r.glob('*RawCt.csv')))])
check('Brazil',b,b['sample'],'pubid only; Salvador overlap unresolved')
save(b.loc[b.month.eq(99),['person','sample','Visit','outcome']+keys],'brazil_recurrence_visit')
add(b[b.month.ne(99)],keys)
save(pd.concat(data,ignore_index=True),'observations')
