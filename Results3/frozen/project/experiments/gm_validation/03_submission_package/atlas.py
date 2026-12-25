import pandas as pd,numpy as np
from pathlib import Path
rel=Path('../../../FINAL_RELEASE')
assets=Path('../02_homologous_alignment')
r=np.load(assets/'reference.npz')
genes=list(r['genes'])
A=rel/'CELL_PROJECTION/18_FINAL_RISK_CELL_LOCK_V4/05_FINAL_LABELS'
m=pd.read_parquet(A/'TB_STATE_FORMAL_RISK_CELLS_V126.parquet',columns=['cell_id','participant_id','disease_group','subtype'])
ix=pd.Index(r['cell']).get_indexer(m.cell_id)
assert len(ix)==214402 and min(ix)>=0 and m.cell_id.is_unique and (r['donor'][ix]==m.participant_id).all()
Z=r['Z'][ix].astype('d')
v=Path('../../sa_discovery/06_treatment_singlecell_mapping/verified')
m.to_csv(v/'atlas_scores.csv',index=False)
np.save(v/'Z.npy',Z)
