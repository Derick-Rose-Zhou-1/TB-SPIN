from base import *
from zipfile import ZipFile
import xml.etree.ElementTree as e
z=ZipFile('original6.xlsx')
ss=[''.join(s.itertext()) for s in e.fromstring(z.read('xl/sharedStrings.xml'))]
def readrow(r):
 return [ss[int(c.findtext('{*}v'))] if c.get('t')=='s' else c.findtext('{*}v') for c in r.findall('{*}c')]
data=[readrow(r) for r in e.fromstring(z.read('xl/worksheets/sheet1.xml')).findall('.//{*}row')]

old=pd.DataFrame(data[1:],columns=['k','gene','fc','q'])
d=pd.read_csv('DE.csv.gz');a=pd.read_csv('ORA.csv.gz')
def add(table,file):
 t=pd.read_csv(file+'.csv.gz');t.task='VisitCox';return pd.concat([table,t],ignore_index=True)
d=add(d,'visit_DE');a=add(a,'visit_ORA')
f=pd.read_csv('fold_DE.csv.gz')
out=[];sig=[]
for (h,k,c),g in d.groupby(['mode','task','control']):
 t={'P180':'180 days','P365':'365 days','Cox':'Cox','VisitCox':'Cox'}.get(k)
 o=set(old[old.k==t].gene)
 for cut in [1.,1.5]:
  z=g[(g.effect>=cut)&(g.q<.05)].sort_values('effect',ascending=False)
  sets=[set(f[(f.control==c)&(f['mode']==l)&(f.task==k)&(f.effect>=cut)&(f.q<.05)].gene) for l in folds]
  common=set.intersection(*sets)
  out.append(dict(mode=h,task=k,control=c,cut=cut,old_n=len(o),new_n=len(z),overlap=len(o&set(z.gene)),shared=';'.join(sorted(o&set(z.gene))),fold_shared=len(common) if h=='adj' and k in tasks+['Cox'] else None,fold_genes=';'.join(sorted(common)) if h=='adj' else ''))
  if cut==1.5:sig.append(z)
save(out,'gene_compare');save(pd.concat(sig),'up_hits');save(a[a.q<.05].sort_values('q'),'enriched')
for k in tasks+['VisitCox']:
 z=a.query("mode=='adj' & control=='within_subtype' & direction=='up' & task==@k & term=='HALLMARK_INTERFERON_GAMMA_RESPONSE'")
 print(k,z.q.values,z.genes.values)
for k in tasks+['VisitCox']:
 z=a.query("mode=='adj' & control=='donor' & direction=='up' & task==@k & q<.05")
 print(k,','.join(z[z.term.str.contains('HUMORAL|CHEMOTAXIS|TRIGLYCERIDE|COMPLEMENT|MITOTIC|COAGULATION|CHEMOKINE')].term)[:240])
