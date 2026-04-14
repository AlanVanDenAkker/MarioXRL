"""
This is the first actual round a participant plays. Afterwards, feedback is generated. Only feedback group gets to see it.
"""

from ps_mario_controller import PSMarioController
import gym_super_mario_bros
from nes_py.wrappers import JoypadSpace
from  wrappers import apply_wrappers
import csv
import time
import os
NO_RUN_MOVEMENT = [
    ["NOOP"],
    ["right"],
    ["right", "A"],
    ["left"],
    ["left", "A"],
    ["A"],
    ['down']
]
action_dict = {i: a for i, a in enumerate(NO_RUN_MOVEMENT)}
from user_params import *
from Feedback_generator import write_explain_files, make_html

feedback_folder = f'./replays/Participant_{nick_name}'
register_nickname() # Check if nick name is already taken.

controller = PSMarioController()

# --- ENV SETUP ---
env = gym_super_mario_bros.make('SuperMarioBros-1-1-v0')
env = JoypadSpace(env, NO_RUN_MOVEMENT)
env = apply_wrappers(env)

env.render()
window = env.unwrapped.viewer._window
window.set_size(700, 657)
window.set_location(400, 200)

def save_csv(rows, path):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(['step', 'action', 'reward'])  # header
        writer.writerows(rows)

run=0
while run < nr_runs:

    if not os.path.exists(feedback_folder):
        os.mkdir(feedback_folder)
    if not os.path.exists(feedback_folder + '/first_round'):
        os.mkdir(feedback_folder + '/first_round')

    feedback_path = f'./replays/Participant_{nick_name}/first_round/run_{run+1}.csv'

    state = env.reset()

    done = False
    total_reward = 0
    r = []

    metadata = []
    step = 0
    action = 0

    while not done:
        action = controller.get_action(action)

        state, reward, done, info = env.step(action)
        if action in [2, 4, 5]:
            reward -= 0.3
        reward /= 30
        r.append(reward)
        total_reward += reward
        env.render()
        time.sleep(1 / 25)

        metadata.append(
            (step, action, reward))

        step += 1

    print(f'Nr. of points achieved: {total_reward:.1f}.')
    while True:
        action = controller.get_action()
        if action == 996:
            # We save the data and go to the next run
            save_csv(metadata, feedback_path)
            env.reset()
            time.sleep(1)
            run += 1
            break
        elif action == 997:
            # We flush the episode, he user does not want feedback here
            env.reset()
            time.sleep(1)
            break
        time.sleep(0.01) # Otherwise the while loop might be overusing:)


write_explain_files(participant=nick_name)
make_html(folder=f"./replays/Participant_{nick_name}/")

env.close()


