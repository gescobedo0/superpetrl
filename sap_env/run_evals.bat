python evaluate.py random scripted checkpoints/attention/seed_42/dqn_step_500000.pt  checkpoints/classic/seed_42/dqn_step_500000.pt --games 200

python evaluate.py checkpoints/attention/seed_42/dqn_step_500000.pt --games 200 --opponent checkpoints/classic/seed_42/dqn_step_500000.pt
python evaluate.py checkpoints/classic/seed_42/dqn_step_500000.pt --games 200 --opponent checkpoints/attention/seed_42/dqn_step_500000.pt


python evaluate.py checkpoints/attention/seed_42/dqn_step_500000.pt checkpoints/attention/seed_42/dqn_step_400000.pt --games 200
python evaluate.py checkpoints/attention/seed_42/dqn_step_500000.pt checkpoints/attention/seed_42/dqn_step_300000.pt --games 200
python evaluate.py checkpoints/attention/seed_42/dqn_step_500000.pt checkpoints/attention/seed_42/dqn_step_200000.pt --games 200
python evaluate.py checkpoints/attention/seed_42/dqn_step_500000.pt checkpoints/attention/seed_42/dqn_step_100000.pt --games 200
python evaluate.py checkpoints/attention/seed_42/dqn_step_500000.pt checkpoints/attention/seed_42/dqn_step_50000.pt --games 200



python evaluate.py checkpoints/classic/seed_42/dqn_step_500000.pt checkpoints/classic/seed_42/dqn_step_400000.pt --games 200
python evaluate.py checkpoints/classic/seed_42/dqn_step_500000.pt checkpoints/classic/seed_42/dqn_step_300000.pt --games 200
python evaluate.py checkpoints/classic/seed_42/dqn_step_500000.pt checkpoints/classic/seed_42/dqn_step_200000.pt --games 200
python evaluate.py checkpoints/classic/seed_42/dqn_step_500000.pt checkpoints/classic/seed_42/dqn_step_100000.pt --games 200
python evaluate.py checkpoints/classic/seed_42/dqn_step_500000.pt checkpoints/classic/seed_42/dqn_step_50000.pt --games 200
