from pynput import keyboard
import gym_super_mario_bros
from gym_super_mario_bros.actions import COMPLEX_MOVEMENT
from nes_py.wrappers import JoypadSpace
import time
import numpy as np
import cv2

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
env.render()
env.unwrapped.viewer._window.set_size(550, 500)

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

    # --- combinaties ---
    if picture:
        return 999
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

pic = 14
done = False
total_reward = 0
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
        time.sleep(0.1)
        continue

    state, reward, done, info = env.step(action)
    total_reward += reward
    env.render()
    time.sleep(1 / 60)

    if 'Key.esc' in pressed_keys:
        break

env.close()
print('Your total reward is', total_reward)
listener.stop()
