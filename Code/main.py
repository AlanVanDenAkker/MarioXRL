from collections import deque

import gym_super_mario_bros

from HelperFunctions import init_env, run_eps_zero

NO_RUN_MOVEMENT = [
    ["NOOP"],
    ["right"],
    ["right", "A"],
    ["left"],
    ["left", "A"],
    ["A"],
    ['down']
]

from nes_py.wrappers import JoypadSpace
from  wrappers import apply_wrappers
from Agent import Agent
import time
import numpy as np
import os

import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

start_time = time.time()
nr_eps = 500_000

env = gym_super_mario_bros.make('SuperMarioBros-1-1-v0')
env = JoypadSpace(env, NO_RUN_MOVEMENT)
env = apply_wrappers(env)

agent = Agent(input_dims=env.observation_space.shape, num_actions=env.action_space.n)

print(agent.device)
print(agent.online_network.device)

rewards = deque([0.], maxlen=500)

eps = -1

while eps < nr_eps:
    eps += 1

    done = False
    env, state, special = init_env(env)

    eps_reward = 0.0

    agent.epsilon = max(0.9999**eps, 0.05)
    agent.learn_step_counter += 1
    agent.sync_networks()

    while not done:
        a = agent.choose_action(state)

        if a in [2, 4, 5]:  # right jump, left jump, jump
            jump_action = True
            action_sequence = [a for _ in range(6)] + [0]
        else:
            jump_action = False
            action_sequence = [a]

        first = True
        for action in action_sequence:
            next_state, reward, done, info = env.step(action)
            if jump_action and first:
                reward -= 0.05
                first = False
            reward /= 30

            if (not info.get("TimeLimit.truncated", False)) and (not (action == 0 and jump_action)):
                agent.store_in_memory(state, action, reward, next_state, done)



            state = next_state

            eps_reward += reward
            # env.render()
            # time.sleep(1/25)

            if done:
                break
        if eps > 100:
            agent.optimize_model()

    if not special:
        rewards.append(eps_reward)


    if eps % 500 == 0:
        agent.save_model(f'./Networks/model_eps_{eps}.pt')

        param_std = agent.parameter_std()

        # simple evaluation copy without exploration
        test_env = gym_super_mario_bros.make('SuperMarioBros-1-1-v0')
        test_env = JoypadSpace(test_env, NO_RUN_MOVEMENT)
        test_env = apply_wrappers(test_env)

        test_agent = Agent(input_dims=test_env.observation_space.shape, num_actions=test_env.action_space.n)
        test_agent.online_network.load_state_dict(agent.online_network.state_dict())

        test_reward = run_eps_zero(test_env, test_agent)
        test_env.close()

        if not os.path.exists(f"./Networks/info.txt"):
            open(f"./Networks/info.txt", "w").close()
        with open(f"./Networks/info.txt", "a") as f:
            f.write(f'eps: {eps}, avg reward: {np.mean(rewards):.3f}, Epsilon: {agent.epsilon:.2f}, Learning Rate: '
                    f'{agent.optimizer.param_groups[1]["lr"]:.6f}, param std: {param_std:.4f}, '
                    f'test reward: {test_reward:.3f}\n')

agent.save_model(f'./Networks/model_eps_{eps}.pt')

env.close()
