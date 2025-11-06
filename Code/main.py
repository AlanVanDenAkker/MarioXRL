import gym_super_mario_bros
from gym_super_mario_bros.actions import COMPLEX_MOVEMENT, RIGHT_ONLY
from nes_py.wrappers import JoypadSpace
from  wrappers import apply_wrappers
from Agent import Agent
import time
import numpy as np

import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

n_episodes = 50_000

env = gym_super_mario_bros.make('SuperMarioBros-1-1-v0')
env = JoypadSpace(env, RIGHT_ONLY)
env = apply_wrappers(env)

agent = Agent(input_dims=env.observation_space.shape, num_actions=env.action_space.n)

for eps in range(n_episodes):
    done = False
    state = env.reset()

    while not done:
        action = agent.choose_action(state)
        next_state, reward, done, info = env.step(action)

        agent.store_in_memory(state, action, reward, next_state, done)

        agent.optimize_model()

        state = next_state
        env.render()

env.close()

