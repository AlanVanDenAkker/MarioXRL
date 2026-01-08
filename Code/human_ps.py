from ps_mario_controller import PSMarioController
from pynput import keyboard
import gym_super_mario_bros
from Agent import Agent
from nes_py.wrappers import JoypadSpace
from  wrappers import apply_wrappers
import torch
import csv
import time
NO_RUN_MOVEMENT = [
    ["NOOP"],
    ["right"],
    ["right", "A"],
    ["left"],
    ["left", "A"],
    ["A"],
    ['down']
]


controller = PSMarioController()

# --- ENV SETUP ---
env = gym_super_mario_bros.make('SuperMarioBros-1-1-v0')
env = JoypadSpace(env, NO_RUN_MOVEMENT)
env = apply_wrappers(env)

env.render()
window = env.unwrapped.viewer._window
window.set_size(700, 657)
window.set_location(400, 200)

# env.unwrapped.viewer._window.set_size(550, 500)
# window.set_location(200, 600)

def save_csv(rows, path):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(['step', 'action', 'reward','q_values'])  # header
        writer.writerows(rows)


state = env.reset()

pic = 33
done = False
agent_in_control = False
total_reward = 0
r = []

metadata = []
step = 0

while True:
    # if agent_in_control:
    #     action = agent.choose_action(state)
    # else:
    #     action = controller.get_action()

    action = controller.get_action()

    # if action == 998:
    #     agent_in_control = True
    #     agent.epsilon = 0.05
    #     print("Agent control enabled; continuing episode automatically.")
    #     action = agent.choose_action(state)
    #
    # q_values = agent.get_q_values(state)

    state, reward, done, info = env.step(action)
    if action in [2, 4, 5]:
        reward -= 0.5
    elif done:
        reward *= 2
    reward /= 30
    print(reward)

    flag_reached = info.get("flag_get", False)
    died = done and not flag_reached and not info.get("TimeLimit.truncated", False)


    r.append(reward)
    total_reward += reward
    env.render()
    time.sleep(1 / 25)

    metadata.append(
        (step, action, reward))

    step += 1

    if done:
        break
        # done = False
        # env.reset()


env.close()

print(total_reward)
save_csv(metadata, "./replays/actions_with_info.csv")

