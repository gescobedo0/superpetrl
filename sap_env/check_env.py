from gymnasium.utils.env_checker import check_env
from sap_env import SuperAutoPetsEnv
import numpy as np

env = SuperAutoPetsEnv()

# 1. Verify Gymnasium compliance
check_env(env)

# 2. Run a random masked rollout
obs, info = env.reset()
done = False
total_reward = 0.0

while not done:
    mask = env.action_masks()
    legal_actions = np.flatnonzero(mask)
    action = int(np.random.choice(legal_actions))

    obs, reward, terminated, truncated, info = env.step(action)
    total_reward += reward
    done = terminated or truncated

print(f"Episode finished | Turn: {info['turn']} | Wins: {info['wins']} | Lives: {info['lives']} | Reward: {total_reward}")