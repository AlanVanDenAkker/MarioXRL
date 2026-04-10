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

from Agent import Agent
import pandas as pd
from HelperFunctions import *
from user_params import *
from DQN import Surrogate

import os
import re
import pandas as pd
from copy import deepcopy

action_dict = {0: 'Do nothing',
 1: 'Go right',
 2: 'Go right and jump',
 3: 'Go left',
 4: 'Go left and jump',
 5: 'Jump',
 6: 'Go down'}


def action_gap(q):
    q = np.array(q)
    best = q.max()
    second = np.partition(q, -2)[-2]
    return best - second

def idx_to_step(idx, df):
    return df.iloc[idx].step

def replay_user(metadata, agent):
    # We replay the actions the user just did and let the diverse-start DQN observe
    agent.epsilon = 0.0
    actions = metadata['action']
    env = gym_super_mario_bros.make('SuperMarioBros-1-1-v0')
    env = JoypadSpace(env, NO_RUN_MOVEMENT)
    env = apply_wrappers(env)

    q_lists = []
    state = env.reset()

    for action in actions:
        if action > 20:
            # This is an error and should not happen, but the continue action is 998, however,
            # the env does not know this action.
            action = 0

        q_values = agent.get_q_values(state)
        q_list = q_values[0].detach().cpu().tolist()
        q_list = [round(q, 5) for q in q_list]
        q_lists.append(q_list)

        state, reward, done, info = env.step(action)

        if done:
            # We still need the last Q-values
            q_values = agent.get_q_values(state)
            q_list = q_values[0].detach().cpu().tolist()
            q_list = [round(q, 5) for q in q_list]
            q_lists.append(q_list)
            break

    metadata['q_list'] = pd.Series(q_lists)
    metadata['value'] = metadata['q_list'].apply(max)
    metadata['rolling_value'] = metadata['value'].rolling(window=11, center=True, min_periods=1).median()

    # Compute state importance as done in Torrey et al.
    metadata['SI'] = metadata['q_list'].apply(lambda q: max(q) - min(q))

    # Compute Mistake Impotance. (best action - human action)
    metadata['MI'] = metadata.apply(
        lambda r: max(r.q_list) - r.q_list[r.action],
        axis=1
    )

    metadata['best_action'] = metadata['q_list'].apply(lambda q: int(np.argmax(q)))

    # A sensitivity score. (best action - second best action)
    metadata['AG'] = metadata['q_list'].apply(action_gap)

    # How far up was the human action
    metadata['rank'] = metadata.apply(
        lambda r: sorted(r.q_list, reverse=True).index(r.q_list[r.action]),
        axis=1
    )

    # The human may take rest, it should not cost discounted points.
    # So if you dont move, you dont lose anything compared to the DQN
    data_clean = deepcopy(metadata[(metadata['action'] != 0) | (metadata['rank'] == 0)])
    data_clean.reset_index(inplace=True, drop=True)

    # Find he dicounted return at each step
    rewards = data_clean['reward'].values
    T = len(rewards)

    discounted_return = np.zeros(T)
    running_return = 0.0

    for t in reversed(range(T)):
        running_return = rewards[t] + 0.99 * running_return
        discounted_return[t] = running_return

    data_clean['discounted_return'] = discounted_return
    data_clean['return gap'] = data_clean['rolling_value'] - data_clean['discounted_return']

    return metadata, data_clean


def write_explain_files(participant):
    # moment of feedback selection algorithm from the thesis is programed here.
    agent = Agent(input_dims=(4, 84, 84), num_actions=7)
    agent.load_model('./Networks/bestanden_run_2/model_eps_65000.pt')
    agent.epsilon = 0.0

    surrogate = Surrogate()
    surrogate.load_state_dict(torch.load('./Networks/Surrogate_model.pth', map_location='cpu'))
    surrogate.eval()

    feedback_folder = f'./replays/Participant_{participant}'

    for run in range(1, nr_runs + 1):
        feedback_path = f'./replays/Participant_{participant}/first_round/run_{run}.csv'

        metadata = pd.read_csv(feedback_path)
        metadata, data_clean = replay_user(metadata, agent)
        metadata.to_csv(feedback_folder + f"/first_round/run_{run}_enhanced.csv", index=False)
        data_clean.to_csv(feedback_folder + f"/first_round/run_{run}_clean.csv", index=False)

        # RG: Return Gap
        RG_max = data_clean['return gap'].argmax()
        proposed_action_step = idx_to_step(RG_max, data_clean)
        actions = metadata['action']

        died = True
        while died:
            # Check if this is a savable state, if not, go back k steps.
            # Save the video of the agent that remains among the living in its attempt.
            actions_before = actions[:proposed_action_step]
            actions_after = actions[proposed_action_step:]

            c=0
            while died and (c < 3):
                # Do n attempts to make a video, while the RL does not die
                env, state = set_env_to_state(actions_before)
                state_color = env.render(mode='rgb_array')
                died = record_RL(env, state, agent, feedback_folder + f"/first_round/RL_replay_{run}.mp4", n_steps=100)
                c += 1

            if died:
                # The agent could not reproduce a state where he did no die, that means this was a fatal state already (likely)
                proposed_action_step -= 5
                continue

            # We found a moment for feedback. Reset the game to that state
            env, state = set_env_to_state(actions_before)
            state_color = env.render(mode='rgb_array')
            state_gray_orig = np.dot(state_color[..., :3], [0.299, 0.587, 0.114]).astype(np.uint8)

            # Explain the agents best action in this state using SARFA algo on the surrogate model as explained in the thesis
            a_star = agent.get_q_values(state).squeeze().argmax().cpu().item()
            saliency = explain_action(state_gray_orig, surrogate, a_star)
            save_saliency_plot(feedback_folder + f'/first_round/human_replay_{run}.png', saliency, state_gray_orig)

            # row = data_clean.iloc[RG_max]
            row = data_clean[data_clean['step'] >= proposed_action_step].iloc[0]
            severity_score = (row['value'] - row['discounted_return']) / row['value'] * 100

            # If the human action in the proposed state is different than the DQN action, correct that in some text.
            # Otherwise just point toward the video
            if row['action'] != row['best_action']:
                feedback = f"""
                                <div style="font-size: 20px;">
                                In this situation, you performed the following action: '{action_dict[row['action']]}' <br>
                                The AI agent thinks you could have done {severity_score:.1f}% better than you did here.<br>
                                In a similar situation, consider performing the action '{action_dict[row['best_action']]}' instead, and see the video for what happens then. <br>
                                </div>
                            """
            else:
                try:
                    i = 1
                    while True:
                        row_action = data_clean.iloc[proposed_action_step + i]
                        if row_action['action'] != row_action['best_action']:
                            best_action = action_dict[row_action['best_action']]
                            break
                        i += 1

                    feedback = f"""
                                    <div style="font-size: 20px;">
                                    In this situation, you performed the following action: '{action_dict[row_action['action']]}' <br>
                                    The AI agent thinks you could have done {severity_score:.1f}% better than you did here.<br>
                                    In a similar situation, consider performing the action '{best_action}' instead, and see the video for what happens then. <br>
                                    </div>
                                """
                except Exception as e:
                    feedback = f"""
                                    <div style="font-size: 20px;">
                                    In this situation, you performed the following action: '{action_dict[row['action']]}' <br>
                                    The AI agent thinks you could have done {severity_score:.1f}% better than you did here.<br>
                                    Watch the videos below and see what you can improve. <br>
                                    </div>
                                """

            with open(f"{feedback_folder}/first_round/feedback_{run}.txt", "w", encoding="utf-8") as f:
                f.write(feedback)

            # Save the video of human gameplay
            record_human(env, actions_after, out_path=feedback_folder + f"/first_round/human_replay_{run}.mp4", n_steps=100)

def make_html(folder):
    # Detecteer runs
    runs = set()
    for f in os.listdir(folder + "/first_round"):
        m = re.match(r"human_replay_(\d+)\.png", f)
        if m:
            runs.add(int(m.group(1)))

    runs = sorted(runs)
    print("Found runs:", runs)

    html = f"""<!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <title>RL Feedback Report for {nick_name}</title>
        <style>
            :root {{
                --bg: #f6f7f9;
                --card: #ffffff;
                --text: #1f2933;
                --muted: #6b7280;
                --accent: #2563eb;
                --border: #e5e7eb;
            }}

            body {{
                font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, Arial, sans-serif;
                margin: 0;
                padding: 40px;
                background: var(--bg);
                color: var(--text);
            }}

            h1 {{
                font-size: 36px;
                margin-bottom: 30px;
            }}

            h2 {{
                font-size: 24px;
                margin: 0 0 20px 0;
            }}

            h3 {{
                font-size: 18px;
                margin: 0 0 12px 0;
                color: var(--muted);
            }}

            .episode {{
                background: var(--card);
                border-radius: 12px;
                padding: 24px 28px;
                margin-bottom: 40px;
                box-shadow: 0 8px 24px rgba(0,0,0,0.06);
                border: 1px solid var(--border);
            }}

            .section {{
                margin-top: 24px;
            }}

            .row {{
                display: flex;
                gap: 32px;
                flex-wrap: wrap;
            }}

            video, img {{
                width: 480px;
                max-width: 100%;
                border-radius: 10px;
                border: 1px solid var(--border);
                background: #000;
            }}

            .label {{
                font-weight: 600;
                margin-bottom: 6px;
            }}

            .feedback-box {{
                background: #f8fafc;
                border-left: 4px solid var(--accent);
                padding: 16px 18px;
                border-radius: 8px;
                margin-top: 12px;
                font-size: 16px;
            }}
    </style>

    </head>
    <body>
    <h1>RL Feedback Report for {nick_name}</h1>
    """

    for i in runs:
        # Lees feedback HTML letterlijk in
        feedback_file = folder + f"/first_round/feedback_{i}.txt"
        if os.path.exists(feedback_file):
            with open(feedback_file, "r", encoding="utf-8") as f:
                feedback_html = f.read()
        else:
            feedback_html = "<p><i>No feedback available.</i></p>"

        html += f"""
            <div class="episode">

            <h2>Episode {i}</h2>

            <div class="section">
                <h3>Saliency map</h3>
                <div class="row">
                    <img src="first_round/human_replay_{i}.png">
                </div>
            </div>

            <div class="section feedback-box">
                {feedback_html}
            </div>

            <div class="section">
                <h3>Replays</h3>
                <div class="row replay-pair">
                    <div>
                        <div class="label">Human</div>
                        <video src="first_round/human_replay_{i}.mp4" muted controls></video>
                    </div>

                    <div>
                        <div class="label">RL Agent</div>
                        <video src="first_round/RL_replay_{i}.mp4" muted controls></video>
                    </div>
                </div>
            </div>

            </div>
    """

    html += """
    <script>
    function setupPair(human, rl) {
        let humanDone = false;
        let rlDone = false;

        function tryRestart() {
            if (humanDone && rlDone) {
                humanDone = false;
                rlDone = false;
                human.currentTime = 0;
                rl.currentTime = 0;
                human.play();
                rl.play();
            }
        }

        human.addEventListener("ended", () => {
            humanDone = true;
            tryRestart();
        });

        rl.addEventListener("ended", () => {
            rlDone = true;
            tryRestart();
        });
    }

    window.addEventListener("load", () => {
        const pairs = document.querySelectorAll(".replay-pair");

        pairs.forEach(pair => {
            const videos = pair.querySelectorAll("video");
            const human = videos[0];
            const rl = videos[1];

            setupPair(human, rl);

            Promise.all([human.play(), rl.play()]).catch(() => {
                console.log("Autoplay blocked by browser policy");
            });
        });
    });
    </script>

    </body>
    </html>
    """
    with open(folder + f"rapport.html", "w", encoding="utf-8") as f:
        f.write(html)

if __name__ == "__main__":
    write_explain_files(participant=nick_name)
    make_html(folder=f"./replays/Participant_{nick_name}/")