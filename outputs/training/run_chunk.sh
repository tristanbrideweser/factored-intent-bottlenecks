cd /home/heavya/ilr/cs59300-ilr-project
PY=/home/heavya/miniconda3/envs/ilr_project/bin/python
echo "=== train (GPU)  $(date '+%H:%M:%S')"
$PY -m training.train --data outputs/datasets/pilot_v3 --name chunk 2>&1 | grep -v WARNING
echo "train exit ${PIPESTATUS[0]}  $(date '+%H:%M:%S')"
echo "=== evaluate best.pt"
$PY -m training.evaluate outputs/training/chunk/best.pt --data outputs/datasets/pilot_v3 2>&1 | grep -v WARNING
echo "evaluate exit ${PIPESTATUS[0]}  $(date '+%H:%M:%S')"
echo FINISHED
