cd "$(dirname "$0")"
PYTHONPATH=${HA_MAIN:-$HOME/ha_1d20405} python egu_recon.py --graph-impl fused --families gcn gat --seeds 2 > egu_run_graph_s2.log 2>&1
A="--families heal --N 8 32"
python egu_recon.py $A --G 1 4 --seeds 2 --kernel 5 --tag k5 > egu_abl_k5.log 2>&1
python egu_recon.py $A --G 4 --N 32 --seeds 1 --kernel 5 --tag k5 >> egu_abl_k5.log 2>&1
python egu_recon.py $A --G 1 4 --seeds 0 1 2 --down-mode maxpool --tag maxpool > egu_abl_maxpool.log 2>&1
python egu_recon.py $A --G 1 4 --seeds 0 1 2 --weight-norm l1 --tag l1 > egu_abl_l1.log 2>&1
python egu_recon.py $A --G 1 4 --seeds 0 1 2 --gauge-type projected_ref --tag projref > egu_abl_projref.log 2>&1
