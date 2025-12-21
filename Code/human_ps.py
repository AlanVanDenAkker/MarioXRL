from ps_mario_controller import PSMarioController
from pynput import keyboard
import gym_super_mario_bros
from gym_super_mario_bros.actions import COMPLEX_MOVEMENT
from Agent import Agent
from nes_py.wrappers import JoypadSpace
from  wrappers import apply_wrappers
import time
import numpy as np
import cv2
import random
action_dict = {i: a for i, a in enumerate(COMPLEX_MOVEMENT)}


controller = PSMarioController()

# --- ENV SETUP ---
env = gym_super_mario_bros.make('SuperMarioBros-1-1-v0')
env = JoypadSpace(env, COMPLEX_MOVEMENT)
env = apply_wrappers(env)

env.render()
window = env.unwrapped.viewer._window
window.set_size(700, 657)
window.set_location(400, 200)

# env.unwrapped.viewer._window.set_size(550, 500)
# window.set_location(200, 600)

agent = Agent(input_dims=env.observation_space.shape, num_actions=env.action_space.n)
agent.load_model('./Networks/model_eps_76000.pth')
agent.epsilon = 0.0


state = env.reset()

pic = 33
done = False
agent_in_control = False
total_reward = 0
r = []

while True:
    if agent_in_control:
        action = agent.choose_action(state)
    else:
        action = controller.get_action()

    if action == 999:
        # We want to save the game state here

    if action == 998:
        agent_in_control = True
        agent.epsilon = 0.05
        print("Agent control enabled; continuing episode automatically.")
        action = agent.choose_action(state)

    state, reward, done, info = env.step(action)
    reward /= 30
    r.append(reward)
    total_reward += reward
    env.render()
    time.sleep(1 / 25)
    if done:
        done = False
        state = env.reset()


