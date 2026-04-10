from collections import deque
import numpy as np
import os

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
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)


def eval_model(agent, env, nr_lr_steps, eps, n_episodes=30):
    old_epsilon = agent.epsilon
    agent.epsilon = 0.05

    episode_rewards = []

    for _ in range(n_episodes):
        done = False
        state = env.reset()
        total_reward = 0.0

        while not done:
            action = agent.choose_action(state)
            next_state, reward, done, info = env.step(action)

            # zelfde reward shaping als training
            if action in [2, 4, 5]:
                reward -= 0.3

            reward /= 30

            total_reward += reward
            state = next_state

        episode_rewards.append(total_reward)

    episode_rewards = np.array(episode_rewards)

    median = float(np.median(episode_rewards))
    mean = float(np.mean(episode_rewards))
    std = float(np.std(episode_rewards))
    min_r = float(np.min(episode_rewards))
    max_r = float(np.max(episode_rewards))

    # --- Append naar CSV ---
    file_exists = os.path.exists("./Networks/bestanden_run_5/info.txt")

    with open("./Networks/bestanden_run_5/info.txt", "a") as f:
        if not file_exists:
            f.write("eps,train_step,median,mean,std,min,max,lr_steps\n")

        f.write(f"{eps},{nr_lr_steps},{median},{mean},{std},{min_r},{max_r}\n")

    agent.epsilon = old_epsilon

nr_lr_steps = -1

env = gym_super_mario_bros.make('SuperMarioBros-1-1-v0')
env = JoypadSpace(env, NO_RUN_MOVEMENT)
env = apply_wrappers(env)

student = Agent(input_dims=(4, 84, 84), num_actions=env.action_space.n)
student_eval = Agent(input_dims=(4, 84, 84), num_actions=env.action_space.n)
teacher = Agent(input_dims=(4, 84, 84), num_actions=env.action_space.n)
teacher.load_model('./Networks/bestanden_run_2/model_eps_65000.pt')


print(student.device)
print(student.online_network.device)
print(teacher.device)
print(teacher.online_network.device)

rewards = deque([0.], maxlen=500)
nstep_buf = deque([], maxlen=student.n)

eps = -1
# Begin while loop
while nr_lr_steps < 6.5e6:
    eps += 1

    # We start with actual optimisation
    episode_reward = 0
    done = False
    nstep_buf.clear()

    # print('actual start')

    # Reset the env to that state
    env, state, special, where_init = init_env(env)

    while not done:
        action = student.choose_action(state)
        next_state, reward, done, info = env.step(action)
        if action in [2, 4, 5]:
            reward -= 0.3

        reward /= 30

        episode_reward += reward

        if not info.get("TimeLimit.truncated", False):
            nstep_buf.append((state, action, reward, next_state, done))
            if done:
                while len(nstep_buf) > 0:
                    R = 0.0
                    for i, (_, _, r, _, _) in enumerate(nstep_buf):
                        R += (student.gamma ** i) * r

                    s0, a0, _, _, _ = nstep_buf[0]
                    _, _, _, sn, dn = nstep_buf[-1]

                    student.store_in_memory(s0, a0, R, sn, dn)
                    nstep_buf.popleft()

            elif len(nstep_buf) == student.n:
                R = 0.0
                for i, (_, _, r, _, _) in enumerate(nstep_buf):
                    R += (student.gamma ** i) * r

                s0, a0, _, _, _ = nstep_buf[0]
                _, _, _, sn, dn = nstep_buf[-1]

                student.store_in_memory(s0, a0, R, sn, dn)

        state = next_state
        # env.render()
        # time.sleep(1/25)

        student.optimize_model()
        nr_lr_steps += 1
        if nr_lr_steps % 10000 == 0:
            test_env = gym_super_mario_bros.make('SuperMarioBros-1-1-v0')
            test_env = JoypadSpace(test_env, NO_RUN_MOVEMENT)
            test_env = apply_wrappers(test_env)
            student_eval.online_network.load_state_dict(student.online_network.state_dict())
            student.save_model(f'./Networks/bestanden_run_5/model_eps_{eps}.pt')

            eval_model(student_eval, test_env, nr_lr_steps, eps)





env.close()
i=0











