#!/bin/bash
cd "$(dirname "$0")"
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv > gpu_state.txt
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv >> gpu_state.txt
PYTHONPATH=${HA_MAIN:-$HOME/ha_1d20405} python egu_indep.py --protocol indep --seeds 0 1 2 --runs heal:G1:N4 heal:G2:N4 heal:G4:N4 flat:N4 gcn:N4 gat:N4 heal:G1:N8 heal:G2:N8 heal:G4:N8 flat:N8 gcn:N8 gat:N8 heal:G1:N16 heal:G2:N16 heal:G4:N16 flat:N16 gcn:N16 gat:N16 heal:G1:N32 heal:G2:N32 heal:G4:N32 flat:N32 gcn:N32 gat:N32 heal:G1:N64 heal:G2:N64 heal:G4:N64 flat:N64 gcn:N64 gat:N64 heal:G1:N128 heal:G2:N128 heal:G4:N128 flat:N128 gcn:N128 gat:N128 >> egu_pareto.log 2>&1
echo PARETO_DONE >> egu_pareto.log
