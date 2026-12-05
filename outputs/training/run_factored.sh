cd /home/heavya/ilr/cs59300-ilr-project
echo "=== train (GPU)  $(date '+%H:%M:%S')"
/home/heavya/miniconda3/envs/ilr_project/bin/python -m training.train --data outputs/datasets/pilot_v3 --name factored 2>&1 | grep --line-buffered -v WARNING
echo "train exit ${PIPESTATUS[0]}  $(date '+%H:%M:%S')"
echo FINISHED
