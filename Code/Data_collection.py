from collections import deque

import gym_super_mario_bros
NO_RUN_MOVEMENT = [
    ["NOOP"],
    ["right"],
    ["right", "A"],
    ["left"],
    ["left", "A"],
    ["A"],
    ['down']
]
from nes_py.wrappers import JoypadSpace
from  wrappers import apply_wrappers
from Agent import Agent
import random
import time
import numpy as np
import os

from HelperFunctions import *

import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

""""
In this file we collect data for training the surrogate model with probabilties of taking a snapshot.
If we take a snapshot the frame is saved, together with the targeted Q-values.

Probabilities are now a minues sign, meaning a snapshot will never be taken. 
This to prevent acidently adding data when running the script.
"""

env = gym_super_mario_bros.make('SuperMarioBros-1-1-v0')
env = JoypadSpace(env, NO_RUN_MOVEMENT)
env = apply_wrappers(env)

env.render()
env.unwrapped.viewer._window.set_size(550, 500)


agent = Agent(input_dims=(4, 84, 84), num_actions=env.action_space.n)
agent.load_model('./Networks/bestanden_run_2/model_eps_65000.pt')
agent.epsilon = 0.2 # High but still performable, adds diversity

records = []
rs = []
steps = []

for eps in range(1600):
    agent.epsilon = 0.2
    done = False
    # state = env.reset()
    env, state, special, where_init = init_env(env) # Do diverse start probabilities
    eps_reward = 0.0

    step = 0

    while not done:

        if random.random() < -0.002:
            # Up the diversity by a lot in a certain area sometimes. This gathers more data
            agent.epsilon = 0.6

        action = agent.choose_action(state)

        next_state, reward, done, info = env.step(action)
        if action in [2, 4, 5]:
            # Small penalty for jumping
            reward -= 0.3

        reward /= 30

        if (random.random() < -0.1) and (step > 4):
            # We take a snapshot and save this state for data.
            best_action, worst_action, importance, q_values = agent.get_state_importance(state)
            q_value = best_action
            color_frame = env.render(mode="rgb_array")

            record = save_step_data(eps, step, state, color_frame, importance, q_values)
            records.append(record)

        state = next_state

        eps_reward += reward

        # Turn these of when collecting data
        env.render()
        time.sleep(1/30)

        step += 1
    print("Episode: {}, Total reward: {}".format(eps, eps_reward))
    steps.append(step)
    rs.append(eps_reward)
env.close()

pd.DataFrame(records).to_csv("./recordings/recordings.csv", index=False)