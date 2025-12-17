import random
from HelperFunctions import prepare_disc_frame, load_params_from_file, get_timelimit
from HelperFunctions import replay_buffer as ReplayBuffer


import gym_super_mario_bros
from gym_super_mario_bros.actions import COMPLEX_MOVEMENT


from nes_py.wrappers import JoypadSpace
from wrappers import apply_wrappers
from Agent import Agent
from Discriminator import Discriminator
import torch
import numpy as np
import os

import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)


def main():
    nr_eps = 50_000

    Z = [0, 1, 2]
    len_Z = len(Z)

    env = gym_super_mario_bros.make('SuperMarioBros-1-1-v0')
    env = JoypadSpace(env, COMPLEX_MOVEMENT)
    env = apply_wrappers(env)

    replay_buffer = ReplayBuffer(len_Z)
    agent = Agent(input_dims=env.observation_space.shape, num_actions=env.action_space.n, len_Z=len_Z, rm=replay_buffer)
    discriminator = Discriminator(input_dims=(1, 32, 32), len_Z=len_Z, rm=replay_buffer)

    delta = -0.4307
    R_target = 81.6 # 0.8 * BASELINE_REWARD
    delta, R_target = load_params_from_file(delta, R_target)

    J_ext_running = np.array([0., 0., 0.], dtype=np.float32)
    J_div_running = np.array([-3., -3., -3.], dtype=np.float32)

    mask_d = torch.zeros(size=(1, len_Z)).squeeze(0).to(agent.device)
    mask_r = torch.zeros(size=(1, len_Z)).squeeze(0).to(agent.device)

    print(agent.device)
    print(agent.online_network.device)
    print(discriminator.online_network.device)

    eps = -1

    while eps < nr_eps:
        eps += 1

        agent.set_epsilon(eps)

        done = False
        state = env.reset()
        r_ex_episode_sum = 0
        r_in_episode_sum = 0

        z = torch.tensor([random.choice(Z)], dtype=torch.float32, device=agent.device)
        z = torch.nn.functional.one_hot(z.long(), num_classes=len_Z).float()
        z_idx = z.argmax().item()

        steps = 0

        while not done:
            action = agent.choose_action(state, z)

            next_state, r_ext, done, info = env.step(action)
            disc_state = prepare_disc_frame(next_state[3])
            r_ext /= 30

            r_int = discriminator.intrinsic_reward(disc_state, z_idx)

            died = done and not info.get("TimeLimit.truncated", False)

            if not info.get("TimeLimit.truncated", False):
                replay_buffer.store_in_memory(state, action, r_ext, r_int, z_idx, next_state, disc_state, died)

            # Accumulate episode returns
            r_ex_episode_sum += r_ext
            r_in_episode_sum += r_int

            state = next_state
            steps += 1

            # env.render()

        if steps > 0:
            # If the rare occasion of mario directly crashing, we don't want div by zero
            J_ext_running[z_idx] = 0.95 * J_ext_running[z_idx] + 0.05 * r_ex_episode_sum
            J_div_running[z_idx] = 0.95 * J_div_running[z_idx] + 0.05 * (r_in_episode_sum / steps)

        # See if we changed the learning params
        delta, R_target = load_params_from_file(delta, R_target)

        if J_div_running[z_idx] >= delta:
            mask_d[z_idx] = 1
        else:
            mask_d[z_idx] = 0

        if J_ext_running[z_idx] >= R_target:
            mask_r[z_idx] = 1
        else:
            mask_r[z_idx] = 0

        for s in range(steps):
            # We will train just as long as the episode took
            discriminator.optimize_model()
            agent.optimize_model(mask_d, mask_r)


        if eps % 100 == 0:

            # --- CREATE FOLDERS IF NEEDED ---
            os.makedirs("./Networks/Actor", exist_ok=True)
            os.makedirs("./Networks/Discriminator", exist_ok=True)

            # --- SAVE MODELS ---
            agent.save_model(f'./Networks/Actor/agent_eps_{eps}.pt')
            discriminator.save_model(f'./Networks/Discriminator/disc_eps_{eps}.pt')

            # --- COLLECT STATS ---
            actor_std = agent.parameter_std()
            disc_std  = discriminator.parameter_std()

            actor_lr = agent.optimizer.param_groups[1]["lr"]

            # DGPO running stats (lists over skills)
            J_ext_list = [float(v) for v in J_ext_running]
            J_div_list = [float(v) for v in J_div_running]

            mask_d_list = [int(v) for v in mask_d]
            mask_r_list = [int(v) for v in mask_r]

            time_limit = get_timelimit(env)

            # --- WRITE INFO ---
            with open("./Networks/info.txt", "a") as f:
                f.write(
                    f"eps: {eps}, \n"
                    f"epsilon: {agent.epsilon:.3f}, \n"
                    f"actor_std: {actor_std:.4f}, disc_std: {disc_std:.4f}, \n"
                    f"actor_lr: {actor_lr:.6f}, \n"
                    f"J_div: {np.round(J_div_list, 3)}, \n"
                    f"J_ext: {np.round(J_ext_list, 3)}, \n"
                    f"mask_d: {mask_d_list}, \n"
                    f"mask_r: {mask_r_list}\n"
                    f"time_limit: {time_limit}, \n"
                    "\n"
                )

    torch.save(agent.online_network.state_dict(),
               f'./Networks/Actor/actor_eps_{eps}.pth')

    torch.save(discriminator.online_network.state_dict(),
               f'./Networks/Discriminator/disc_eps_{eps}.pth')

    env.close()

if __name__ == "__main__":
    import multiprocessing as mp
    mp.set_start_method("spawn", force=True)
    main()

