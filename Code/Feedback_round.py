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

participant = 1
nr_runs = 3

feedback_folder = f'./replays/Participant_{participant}'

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



for run in range(nr_runs):

    if not os.path.exists(feedback_folder):
        os.mkdir(feedback_folder)

    feedback_path = f'./replays/Participant_{participant}/run_{run+1}.csv'

    state = env.reset()

    done = False
    total_reward = 0
    r = []

    metadata = []
    step = 0

    while not done:
        action = controller.get_action()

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

    save_csv(metadata, feedback_path)
    env.reset()

env.close()


