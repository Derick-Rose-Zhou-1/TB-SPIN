from bridge import *
src=Path('../08_progression_background/common.py').read_text()
exec('def shuffle'+src.split('def shuffle')[1].split('H=read')[0])
cal=np.load('../08_progression_background/cal.npz')
u=pd.read_csv(P/'landmarks.csv')
arr={};record=[]
for i,f in enumerate(F):
 mask=(u.cohort!=f).values;g=u[mask].reset_index(drop=True)
 y=g[['y_true','y365','late']].values
 labels=shuffle(g,y,1000,20261225+i)
 for j,k in enumerate(K+['P180_365']):
  yy=labels[:,:,j]
  arr[f+k]=train(cal[f][mask],yy,weights(g,yy))
  record.append(dict(heldout=f,task=k,positive=sum(y[:,j]==1),fixed_positive=sum((y[:,j]==1)&(yy==1).all(0))))
np.savez('new_perm.npz',**arr);save(record,'exchange')
s=Path('null.py').read_text().replace("b[1000:]","arr[f+k]").replace("b[:1000]","b").replace("save(out,'null')","save(out,'new_null')").replace("save(z,'null_summary')","save(z,'new_null_summary')")
exec(s)
assert list(out[out.perm==0].shared)==[21027,8872]
s=s.replace('for k in K:',"for k in ['P180','P180_365']:").replace("'new_null","'late_null")
exec(s)
