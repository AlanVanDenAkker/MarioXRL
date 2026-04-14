from ps_mario_controller import PSMarioController
import gym_super_mario_bros
from Agent import Agent
from nes_py.wrappers import JoypadSpace
from  wrappers import apply_wrappers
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

"""
This gives participants the opportunity to get fermilar with the controls, without messing up their results in the actual experiment.
"""

controller = PSMarioController()

# --- ENV SETUP ---
env = gym_super_mario_bros.make('SuperMarioBros-2-1-v0')
env = JoypadSpace(env, NO_RUN_MOVEMENT)
env = apply_wrappers(env)

env.render()
window = env.unwrapped.viewer._window
window.set_size(700, 657)
window.set_location(400, 200)

state = env.reset()

done = False
r = []

total_reward = 0
action = 0
while True:

    action = controller.get_action(action)


    state, reward, done, info = env.step(action)

    if action in [2, 4, 5]:
        reward -= 0.3
    reward /= 30
    total_reward += reward

    env.render()
    time.sleep(1 / 25)

    if done:
        print(f'Nr. of points achieved: {total_reward:.1f}.')

        state = env.reset()
        total_reward = 0
        while True:
            action = controller.get_action()
            if action == 996:
                time.sleep(1)
                break
            elif action == 997:
                time.sleep(1)
                break
            time.sleep(0.01)  # Otherwise the while loop might be overusing:)


env.close()