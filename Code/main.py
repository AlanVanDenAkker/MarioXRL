from collections import deque

import gym_super_mario_bros
from gym_super_mario_bros.actions import COMPLEX_MOVEMENT, RIGHT_ONLY

from nes_py.wrappers import JoypadSpace
from  wrappers import apply_wrappers
from Agent import Agent
import time
import numpy as np
import os

import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

start_time = time.time()
nr_eps = 80_000

env = gym_super_mario_bros.make('SuperMarioBros-1-1-v0')
env = JoypadSpace(env, COMPLEX_MOVEMENT)
env = apply_wrappers(env)

agent = Agent(input_dims=env.observation_space.shape, num_actions=env.action_space.n)

print(agent.device)
print(agent.online_network.device)

rewards = deque([0.], maxlen=500)

eps = -1

while eps < nr_eps:
    eps += 1
    # Lower the epsilon of the agent over each episode
    progress = min(eps / nr_eps, 1.0)
    agent.epsilon = agent.eps_min + (agent.eps_start - agent.eps_min) * np.exp(-5 * progress)

    done = False
    state = env.reset()
    eps_reward = 0.0

    while not done:
        action = agent.choose_action(state)
        next_state, reward, done, info = env.step(action)

        died = done and not info.get("TimeLimit.truncated", False)

        if not info.get("TimeLimit.truncated", False):
            agent.store_in_memory(state, action, reward, next_state, died)

        if eps > 100:
            agent.optimize_model()

        state = next_state

        eps_reward += reward

    rewards.append(eps_reward)


    if eps % 500 == 0:
        agent.save_model(f'./Networks/model_eps_{eps}.pth')

        if not os.path.exists(f"./Networks/info.txt"):
            open(f"./Networks/info.txt", "w").close()
        with open(f"./Networks/info.txt", "a") as f:
            f.write(f'eps: {eps}, avg reward: {np.mean(rewards):.3f}, Epsilon: {agent.epsilon:.2f}, Learning Rate: '
                    f'{agent.optimizer.param_groups[0]["lr"]:.4f}\n')

agent.save_model(f'./Networks/model_eps_{eps}.pth')

env.close()

