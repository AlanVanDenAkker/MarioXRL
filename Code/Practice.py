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


controller = PSMarioController()

# --- ENV SETUP ---
env = gym_super_mario_bros.make('SuperMarioBros-1-1-v3')
env = JoypadSpace(env, NO_RUN_MOVEMENT)
env = apply_wrappers(env)

env.render()
window = env.unwrapped.viewer._window
window.set_size(700, 657)
window.set_location(400, 200)

state = env.reset()

done = False
r = []

while True:

    action = controller.get_action()

    state, reward, done, info = env.step(action)

    env.render()
    time.sleep(1 / 25)

    if done:
        state = env.reset()


env.close()