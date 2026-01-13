from ps_mario_controller import PSMarioController
import gym_super_mario_bros
from gym_super_mario_bros.actions import COMPLEX_MOVEMENT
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

agent = Agent(input_dims=env.observation_space.shape, num_actions=env.action_space.n)
agent.load_model('./Networks/model_eps_57000.pt')

def save_csv(rows, path):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(['step', 'action', 'reward','q_values'])  # header
        writer.writerows(rows)


state = env.reset()

done = False
agent_in_control = False
total_reward = 0
r = []

metadata = []
step = 0
last_round = False

while not done or last_round:
    if agent_in_control:
        action = agent.choose_action(state)
    else:
        action = controller.get_action()

    if action == 998:
        agent_in_control = True
        agent.epsilon = 0.05
        print("Agent control enabled; continuing episode automatically.")
        action = agent.choose_action(state)

    q_values = agent.get_q_values(state)

    if not done:
        state, reward, done, info = env.step(action)
        reward /= 30
        r.append(reward)
        total_reward += reward
    env.render()
    time.sleep(1 / 25)

    q_list = q_values[0].detach().cpu().tolist()
    q_list = [round(q, 5) for q in q_list]

    metadata.append(
        (step, action, reward, q_list))

    step += 1

    if done:
        if last_round:
            # Dit was de extra ronde → nu definitief stoppen
            last_round = False
        else:
            # Eerste keer dat done True wordt → nog 1 extra iteratie toestaan
            last_round = True

env.close()

save_csv(metadata, "./replays/actions_with_info.csv")