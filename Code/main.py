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
total_training_seconds = int(24 * 60**2) # Training time in secs

env = gym_super_mario_bros.make('SuperMarioBros-1-1-v0')
env = JoypadSpace(env, COMPLEX_MOVEMENT)
env = apply_wrappers(env)

agent = Agent(input_dims=env.observation_space.shape, num_actions=env.action_space.n)
agent.load_model('./Networks/model_eps_8400.pth')

print(agent.device)
print(agent.online_network.device)

rewards = deque([0.], maxlen=400)

eps = 8400
elapsed = 0

while elapsed < total_training_seconds:
    eps += 1
    # Lower the epsilon of the agent over each episode
    elapsed = time.time() - start_time
    progress = min(elapsed / total_training_seconds, 1.0)
    agent.epsilon = agent.eps_min + (agent.eps_start - agent.eps_min) * np.exp(-3 * progress)

    done = False
    state = env.reset()
    eps_reward = 0.0

    while not done:
        action = agent.choose_action(state)
        next_state, reward, done, info = env.step(action)

        agent.store_in_memory(state, action, reward, next_state, done)

        if eps > 100:
            # Let's first fill up the rm a bit
            agent.optimize_model()
            agent.optimize_model()

        state = next_state

        eps_reward += reward

    rewards.append(eps_reward)


    if eps % 400 == 0:
        print(eps)
        agent.save_model(f'./Networks/model_eps_{eps}.pth')

        if not os.path.exists(f"./Networks/info.txt"):
            open(f"./Networks/info.txt", "w").close()
        with open(f"./Networks/info.txt", "a") as f:
            f.write(f'eps: {eps}, avg reward: {np.mean(rewards):.3f}, Epsilon: {agent.epsilon:.2f}, elapsed {elapsed/3600:.2f}h\n')

agent.save_model(f'./Networks/model_eps_{eps}.pth')

for i in range(3000):
    # Train on the last set of transitions
    agent.optimize_model()

agent.save_model(f'./Networks/model_eps_last.pth')
env.close()

