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

# Set up the environment
env = gym_super_mario_bros.make('SuperMarioBros-1-1-v0')
env = JoypadSpace(env, NO_RUN_MOVEMENT)
env = apply_wrappers(env)

# Define the agent
agent = Agent(input_dims=(4, 84, 84), num_actions=env.action_space.n)

print(agent.device)
print(agent.online_network.device)

# set up the rolling reward and 3-step return buffer.
rewards = deque([0.], maxlen=500)
nstep_buf = deque([], maxlen=agent.n)

eps = -1

while eps < nr_eps:
    eps += 1

    done = False
    env, state, special = init_env(env) # Diverse start probabilities as described in the thesis
    nstep_buf.clear() # Make sure no states from previous episode remain in the buffer for the 3-step return

    eps_reward = 0.0 # keep track of reward

    while not done:
        action = agent.choose_action(state) # Epsilon-greedy action

        next_state, reward, done, info = env.step(action)
        if action in [2, 4, 5]:
            # Small penalty for jumping for more human like behaviour
            reward -= 0.3

        reward /= 30 # Stability reasons

        if not info.get("TimeLimit.truncated", False):
            # The n-step return loop
            nstep_buf.append((state, action, reward, next_state, done))
            if done:
                while len(nstep_buf) > 0:
                    R = 0.0
                    for i, (_, _, r, _, _) in enumerate(nstep_buf):
                        R += (agent.gamma ** i) * r

                    s0, a0, _, _, _ = nstep_buf[0]
                    _, _, _, sn, dn = nstep_buf[-1]

                    agent.store_in_memory(s0, a0, R, sn, dn)
                    nstep_buf.popleft()

            elif len(nstep_buf) == agent.n:
                # For if the agent dies, we still save the last steps
                R = 0.0
                for i, (_, _, r, _, _) in enumerate(nstep_buf):
                    R += (agent.gamma ** i) * r

                s0, a0, _, _, _ = nstep_buf[0]
                _, _, _, sn, dn = nstep_buf[-1]

                agent.store_in_memory(s0, a0, R, sn, dn)

        state = next_state

        eps_reward += reward
        # env.render()
        # time.sleep(1/250)
        if eps > 100:
            agent.optimize_model()

    if not special:
        rewards.append(eps_reward) # Only save the rewards if we started at the beginning.


    if eps % 500 == 0:
        agent.save_model(f'./Networks/model_eps_{eps}.pt')

        param_std = agent.parameter_std()

        # simple evaluation copy without exploration
        test_env = gym_super_mario_bros.make('SuperMarioBros-1-1-v0')
        test_env = JoypadSpace(test_env, NO_RUN_MOVEMENT)
        test_env = apply_wrappers(test_env)

        test_agent = Agent(input_dims=(4, 84, 84), num_actions=test_env.action_space.n)
        test_agent.online_network.load_state_dict(agent.online_network.state_dict())

        test_reward = run_eps_zero(test_env, test_agent)
        test_env.close()

        if not os.path.exists(f"./Networks/info.txt"):
            open(f"./Networks/info.txt", "w").close()
        with open(f"./Networks/info.txt", "a") as f:
            f.write(f'eps: {eps}, avg reward: {np.mean(rewards):.3f}, Epsilon: {agent.epsilon:.2f}, Learning Rate: '
                    f'{agent.optimizer.param_groups[0]["lr"]:.6f}, param std: {param_std:.4f}, '
                    f'test reward: {test_reward:.3f}\n')

agent.save_model(f'./Networks/model_eps_{eps}.pt')

env.close()
