"""
We can rewatch runs from every participant by replaying the actions.
We can also run their speed running ability in a run, as described in the thesis.
"""

import csv
import time
import gym_super_mario_bros
import numpy as np
import pandas as pd
from nes_py.wrappers import JoypadSpace
from  wrappers import apply_wrappers

NO_RUN_MOVEMENT = [
    ["NOOP"],
    ["right"],
    ["right", "A"],
    ["left"],
    ["left", "A"],
    ["A"],
    ["down"]
]

action_dict = {
    0: 'Do nothing',
    1: 'Go right',
    2: 'Go right and jump',
    3: 'Go left',
    4: 'Go left and jump',
    5: 'Jump',
    6: 'Go down'
}
name = 'Siem'
round_ = 1
run = 4

participant = f'Participant_{name}'
if round_ == 1:
    round_ = 'first_round'
elif round_ == 2:
    round_ = 'second_round'
else:
    raise ValueError('invalid round')

path = f'./replays/{participant}/{round_}/run_{run}.csv'

df = pd.read_csv(path)
actions = df['action'].values

env = gym_super_mario_bros.make('SuperMarioBros-1-1-v0')
env = JoypadSpace(env, NO_RUN_MOVEMENT)
env = apply_wrappers(env)

state = env.reset()
env.render()
env.unwrapped.viewer._window.set_size(550, 500)

total_reward = 0.0

x_positions = []
dx_list = []
prev_x = None

for action in actions:
    next_state, reward, done, info = env.step(action)

    current_x = info.get("x_pos", None)
    if current_x is not None:
        x_positions.append(current_x)
        if prev_x is not None:
            dx_list.append(current_x - prev_x)
        prev_x = current_x

    env.render()
    time.sleep(1/30)

    if done:
        break

env.close()

# Summary statistics
fps = 30


if len(dx_list) > 0:
    avg_dx_per_step = np.mean(dx_list)
    avg_dx_per_sec = avg_dx_per_step * fps

    print(f"average x-speed:     {avg_dx_per_sec:.3f}     pixels/second")
    # print(f"{avg_dx_per_sec:.3f}")
else:
    print("No x-speed data could be computed.")