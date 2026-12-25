from bridge import *
import h5py
from scipy import sparse
from scipy.stats import wilcoxon,false_discovery_control as bh,hypergeom
m=init();L=np.load('high.npz')
exec((V/'compare.py').read_text().split('from base import *')[1].split("d=pd.read_csv")[0].replace("'original6.xlsx'","V/'original6.xlsx'"))
rel=R
exec(Path('../08_progression_background/expression.py').read_text().split('from scipy.sparse')[1].split('\n',1)[1].split('I=np.load')[0])
X=sparse.csr_matrix((z['data'][:],z['indices'][:],ptr),shape=z.attrs['shape'])[idx][:,gi]
genes=gt.gene_symbol.to_numpy()
gmt=R.parent/'inputs/gmt'
terms=[]
for f in [gmt/k for k in ['c2.cp.kegg_legacy.v2025.1.Hs.symbols.gmt', 'c2.cp.reactome.v2025.1.Hs.symbols.gmt', 'c5.go.bp.v2025.1.Hs.symbols.gmt', 'h.all.v2025.1.Hs.symbols.gmt']]:
 for line in f.read_text().splitlines():
  a,_,*gg=line.split('\t')
  if len(gg)>=10:terms.append((a,set(gg)))
assert terms
out=[];hits=[];summary=[]
for control in ['donor','within_subtype']:
 g=m.groupby(['participant_id']+(['subtype'] if control!='donor' else [])).ngroup().values
 for k,title in [('P180','180 days'),('P365','365 days'),('Cox','Cox')]:
  ori=set(old[old.k==title].gene)
  for name in (['M0','M5','M6'] if k=='Cox' else ['M0','M1exact','M1_head','M1_noWeight','old000','old100','pool101','pool111','M5','M6']):
   a=L[name+k].astype(int) if k!='Cox' else (m.Cox if name=='M0' else pd.read_parquet(V/'visit_cells.parquet',columns=[('Coxraw' if name=='M5' else 'Coxadj')]).iloc[:,0]).to_numpy(int)
   G=sparse.csr_matrix((np.ones(len(g)),(2*g+a,np.arange(len(g)))),shape=(2*(max(g)+1),len(g)))
   ok=np.array(G.sum(1)).reshape(-1,2).min(1)>=10
   donor=m.groupby(g).participant_id.first().values[ok]
   B=(G[np.repeat(ok,2)]@X).toarray();keep=B.sum(0)>=10;B=B[:,keep]
   v=np.log2(.5+1e6*B/B.sum(1)[:,None]);dif=pd.DataFrame(v[1::2]-v[::2]).groupby(donor).mean().values
   fc=dif.mean(0);pv=np.nan_to_num(wilcoxon(dif,axis=0,method='approx').pvalue,nan=1);q=bh(pv)
   meta=dict(stage=name,task=k,control=control,n=len(dif))
   out.append(pd.DataFrame(dict(**meta,gene=genes[keep],effect=fc,p=pv,q=q)))
   bg=set(genes[keep])
   for direction,flag in [('up',fc>=1),('down',fc<=-1)]:
    sel=set(genes[keep][flag&(q<.05)]);tab=[]
    for term,gg in terms:
     gs=bg&gg
     if 10<=len(gs)<=500:tab.append((term,len(gs),len(gs&sel)))
    df=pd.DataFrame(tab,columns=['term','size','hits']);df['p']=hypergeom.sf(df.hits-1,len(bg),df['size'],len(sel));df['q']=bh(df.p.values)
    hits.append(df.assign(**meta,direction=direction))
    summary.append(dict(**meta,direction=direction,genes=len(sel),old=len(ori),overlap=len(sel&ori),ifng=df.loc[df.term.eq('HALLMARK_INTERFERON_GAMMA_RESPONSE'),'q'].iloc[0],terms=sum(df.q<.05)))
   print(meta,flush=True);save(summary,'functional_summary')
pd.concat(out).to_csv('genes.csv.gz',index=False);pd.concat(hits).to_csv('terms.csv.gz',index=False)
