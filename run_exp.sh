cd /home/ubuntu/research/long_horizon_testing

# quick smoke (~minutes) — sanity check before the long run
CUDA_VISIBLE_DEVICES=1 ./run.sh python eval_distractor.py \
    --cache-lengths 2048 4096 32768 65536 --num-passages 10

# full sweep: 3 content types × 5 lengths × 40 passages
CUDA_VISIBLE_DEVICES=1 ./run.sh python eval_distractor.py

# plot
CUDA_VISIBLE_DEVICES=1 ./run.sh python plot_distractor.py
