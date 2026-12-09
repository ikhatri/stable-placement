STARTDATE=$(date +%Y-%m-%d\ %H:%M:%S)
for g in "0" "2" "4" "6" "8" "10"
do
    # MUJOCO_GL=egl python simulator/libero_simulator.py --tasks-file ./simulator/libero_bddl/our_tasks.yaml --seed 1000 --n-episodes 10 --guidance_scale $g --max-steps=500 --save-traj --out outputs/traj
    echo $g
done
echo `find outputs/traj/ -maxdepth 1 -type d -newermt "$STARTDATE"`