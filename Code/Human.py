from pynput import keyboard
import gym_super_mario_bros
from Agent import Agent
from nes_py.wrappers import JoypadSpace
from  wrappers import apply_wrappers
import time
import numpy as np
import cv2
import csv
NO_RUN_MOVEMENT = [
    ["NOOP"],
    ["right"],
    ["right", "A"],
    ["left"],
    ["left", "A"],
    ["A"],
    ['down']
]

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
env = JoypadSpace(env, NO_RUN_MOVEMENT)
env = apply_wrappers(env)

env.render()
env.unwrapped.viewer._window.set_size(550, 500)


stat = env.reset()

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
        writer.writerow(['step', 'action', 'reward','q_values'])  # header
        writer.writerows(rows)

agent = Agent(input_dims=env.observation_space.shape, num_actions=env.action_space.n)
agent.load_model('./Networks/model_eps_57000.pt')
metadata = []

pic = 22
done = False
total_reward = 0
r = []
step = 0
while not done:
    action = map_keys()

    if action == 999:
        # we want to save the state
        last_frame = state
        np.save(f"./recordings/human/state_{pic}.npy", last_frame)

        # 2. Color image for presentation
        color_frame = env.render(mode="rgb_array")
        cv2.imwrite(f"./recordings/human/state_{pic}_color.png", cv2.cvtColor(color_frame, cv2.COLOR_RGB2BGR))
        pic += 1
        time.sleep(0.3)
        action = 0



    state, reward, done, info     = env.step(action)
    reward /= 30
    r.append(reward)
    total_reward += reward
    env.render()
    time.sleep(1/25)

    q_values = agent.get_q_values(state)
    q_list = q_values[0].detach().cpu().tolist()
    q_list = [round(q, 5) for q in q_list]

    metadata.append(
        (step, action, reward, q_list))

    step += 1

    if 'Key.esc' in pressed_keys:
        break

env.close()
print(f"minR: {min(r):.4f}, meanR: {sum(r)/len(r):.4f}, maxR: {max(r):.4f}")
print('Your total reward is', total_reward)
save_csv(metadata, "./replays/actions_with_info.csv")
listener.stop()