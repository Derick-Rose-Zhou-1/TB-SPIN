set -euo pipefail
G=$PWD/experiments/gm_validation
S=$PWD/experiments/sa_discovery
run(){ for f in "$@";do echo "$(date -Iseconds) $PWD $f"; python -u "$f.py"; done; }
cd "$G/02_homologous_alignment"
run train
cd "$G/03_submission_package"
run atlas
for k in GSE79362 GSE94438;do python -u loco.py "$k";done
cmp GSE79362/landmarks.csv GSE94438/landmarks.csv
cp GSE79362/landmarks.csv .
(cd "$S/04_treatment_discordance";run prepare; cd "$S/13_progression_treatment";run extract;cd "$S/06_treatment_singlecell_mapping";run verified/endpoints) > "$S/treatment.log" 2>&1 &
tr=$!
cd "$S/08_progression_background";run calibrate
cd "$S/12_result3";run fit visit cells visit_cells
python -c "import pandas as pd;pd.read_csv('clinical.csv').query(\"mode!='archive'\").to_csv('fig3a.csv',index=False,float_format='%.11g')"
(cd "$S/13_progression_treatment";run index) > "$S/index.log" 2>&1 &
ix=$!
(cd "$S/15_projection_bridge";run bridge evaluate isolate head null independent functional) > "$S/bridge.log" 2>&1 &
br=$!
wait "$tr"
cd "$S/14_treatment_transfer";run freeze compare14 clinical14 sensitivity extra verify14
wait "$ix";wait "$br"
cd "$S/15_projection_bridge";run release
echo COMPLETE
