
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

import os
import pandas as pd
from pathlib import Path

action_dict = {i: a for i, a in enumerate(NO_RUN_MOVEMENT)}

def make_html(INPUT_DIR = "./replays", OUTPUT_HTML = "./report.html"):

    html = []
    html.append("""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8">
    <title>RL Feedback Report</title>
    <style>
      body { font-family: Arial, sans-serif; margin: 40px; }
      h1, h2 { margin-bottom: 10px; }
      .row { display: flex; gap: 30px; margin-bottom: 40px; }
      video, img { width: 480px; border: 1px solid #ccc; }
      table { border-collapse: collapse; margin-top: 20px; }
      th, td { border: 1px solid #ccc; padding: 6px 10px; font-size: 14px; }
      th { background: #f0f0f0; }
    </style>
    </head>
    <body>
    <h1>RL Feedback Report</h1>
    """)

    files = sorted(os.listdir(INPUT_DIR))

    # -------------------------
    # Images
    # -------------------------
    images = [f for f in files if f.endswith(".png")]

    if images:
        html.append("<h2>Images</h2><div class='row'>")
        for img in images:
            html.append(f"""
            <div>
              <p><b>{img}</b></p>
              <img src="{img}">
            </div>
            """)
        html.append("</div>")

    html.append(feedback)

    # -------------------------
    # Video section
    # -------------------------
    videos = []
    if "human_replay.mp4" in files:
        videos.append("human_replay.mp4")
    if "RL_replay.mp4" in files:
        videos.append("RL_replay.mp4")

    if videos:
        html.append("<h2>Replays</h2><div class='row'>")
        for v in videos:
            html.append(f"""
            <div>
              <p><b>{v}</b></p>
              <video id="{v.replace('.', '_')}" src="{v}" muted controls></video>
            </div>
            """)
        html.append("</div>")

    # -------------------------
    # CSV tables
    # -------------------------
    csvs = [f for f in files if f.endswith(".csv")]

    for csv in csvs:
        df = pd.read_csv(Path(INPUT_DIR) / csv)
        html.append(f"<h2>{csv}</h2>")
        html.append(df.to_html(index=False, border=0))

    # -------------------------
    # Video synchronisatie (JavaScript)
    # -------------------------
    html.append("""
    <script>
    const human = document.getElementById("human_replay_mp4");
    const rl = document.getElementById("RL_replay_mp4");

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

    // start beide tegelijk bij pagina-load
    window.addEventListener("load", () => {
      Promise.all([
        human.play(),
        rl.play()
      ]).catch(() => {
        console.log("Autoplay geblokkeerd tot user interaction");
      });
    });
    </script>

    </body>
    </html>
    """)

    with open(Path(INPUT_DIR) / OUTPUT_HTML, "w") as f:
        f.write("\n".join(html))

    print(f"HTML rapport gegenereerd: {Path(INPUT_DIR) / OUTPUT_HTML}")


if __name__ == "__main__":
    agent = Agent(input_dims=(4, 51, 84), num_actions=7)
    agent.load_model('./Networks/model_eps_106500.pt')
    agent.epsilon = 0.0

    metadata = pd.read_csv('./replays/actions_with_info.csv')
    step=181
    print(step)
    row = metadata.iloc[step]

    feedback = f"""
                <div style="font-size: 20px;">
                In this situation, you performed the following action: {action_dict[row['action']]} <br>
                The AI agent thinks you could have done {(100 /row['discounted_return'] * row['value']) - 100:.1f}% better than you did here.<br>
                In a similar situation, consider doing {action_dict[row['best_action']]} instead and see the video for what happens than. <br>
                </div>
                """

    actions = metadata['action'][:-1]
    actions_before = actions[:step]
    actions_after = actions[step:]
    env, state = set_env_to_state(actions_before)
    record_human(env, actions_after, out_path="./replays/human_replay.mp4", n_steps=100)

    env, state = set_env_to_state(actions_before)
    state_color = env.render(mode='rgb_array')
    state_gray = np.dot(state_color[..., :3], [0.299, 0.587, 0.114]).astype(np.uint8)
    state_gray = cv2.resize(state_gray,(84, 84), interpolation=cv2.INTER_AREA)
    img = np.array(state).copy()
    saliency = explain_action(img, agent)
    save_saliency_plot('./replays/human_replay.png', saliency, state_gray)
    record_RL(env, state, agent, "./replays/RL_replay.mp4", n_steps=100)

    make_html()



