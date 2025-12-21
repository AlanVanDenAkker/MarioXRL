from pynput import keyboard
import gym_super_mario_bros
from gym_super_mario_bros.actions import COMPLEX_MOVEMENT
from Agent import Agent
from nes_py.wrappers import JoypadSpace
import csv

from  wrappers import apply_wrappers
import time
import numpy as np
import cv2
action_dict = {i: a for i, a in enumerate(COMPLEX_MOVEMENT)}

# --- GLOBAL KEY STATE ---
pressed_keys = set()

def on_press(key):
    pressed_keys.add(str(key))

def on_release(key):
    if str(key) in pressed_keys:
        pressed_keys.remove(str(key))

listener = keyboard.Listener(on_press=on_press, on_release=on_release)
listener.start()

# --- ENV SETUP ---
env = gym_super_mario_bros.make('SuperMarioBros-1-1-v0')
env = JoypadSpace(env, COMPLEX_MOVEMENT)
env = apply_wrappers(env)

env.render()
env.unwrapped.viewer._window.set_size(550, 500)

agent = Agent(input_dims=env.observation_space.shape, num_actions=env.action_space.n)
agent.load_model('./Networks/model_eps_76000.pth')
agent.epsilon = 0.0


state = env.reset()

# --- LOOP ---
def map_keys():
    # Gebruik pijltjes + spatie (jump) + shift (run)
    right = 'Key.right' in pressed_keys
    left  = 'Key.left' in pressed_keys
    up    = 'Key.up' in pressed_keys
    down  = 'Key.down' in pressed_keys
    jump  = 'Key.space' in pressed_keys  # = 'A'
    run   = 'Key.shift' in pressed_keys  # = 'B'
    picture = 'Key.enter' in pressed_keys
    NN = 'Key.cmd_r' in pressed_keys

    # --- combinaties ---
    if picture:
        return 999
    if NN:
        return 998
    elif right and jump and run:
        return 4  # right + A + B
    elif right and jump:
        return 2  # right + A
    elif right and run:
        return 3  # right + B
    elif right:
        return 1  # right
    elif left and jump and run:
        return 9  # left + A + B
    elif left and jump:
        return 7  # left + A
    elif left and run:
        return 8  # left + B
    elif left:
        return 6  # left
    elif jump:
        return 5  # A only
    elif down:
        return 10  # down
    elif up:
        return 11  # up
    else:
        return 0  # NOOP

def save_csv(rows, path):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(['action', 'SI', 'MI'])  # header
        writer.writerows(rows)

pic = 33
done = False
total_reward = 0
r = []

metadata = []
frame_nr = 0

while not done:
    q_values = agent.get_q_values(state)

    frame_nr += 1
    action = map_keys()

    if action == 998:
        pref_action = agent.choose_action(state)
        pref_action = action_dict[pref_action]
        max_q, min_q, importance, _ = agent.get_state_importance(state)
        print(f"preferred action: {pref_action}, v(s): {max_q:.3f}, I(s): {importance:.3f}")
        time.sleep(0.3)
        action = 0
        continue


    state, reward, done, info     = env.step(action)
    reward /= 30
    r.append(reward)
    total_reward += reward
    env.render()
    time.sleep(1/25)

    state_importance = q_values.max().item() - q_values.min().item()
    mistake_importance = q_values.max().item() - q_values.squeeze(0)[action].item()

    metadata.append((action, state_importance, mistake_importance))

    if 'Key.esc' in pressed_keys:
        break

env.close()

save_csv(metadata, "./replays/actions_with_info.csv")



