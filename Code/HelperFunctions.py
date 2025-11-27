import numpy as np
import pandas as pd
import os
import cv2

def save_step_data(episode, step, state, color_image, importance, q_values=None, save_dir="recordings"):
    """
    Sla relevante informatie per stap op voor latere XAI-analyse.
    """
    os.makedirs(save_dir, exist_ok=True)
    np_dir = os.path.join(save_dir, "states")
    img_dir = os.path.join(save_dir, "visuals")
    os.makedirs(np_dir, exist_ok=True)
    os.makedirs(img_dir, exist_ok=True)
    # Grayscale frame opslaan

    np.save(os.path.join(np_dir, f"ep{episode:02d}_st{step:05d}.npy"), state)

    # 2. Color image for presentation
    cv2.imwrite(os.path.join(img_dir, f"ep{episode:02d}_st{step:05d}.png"), cv2.cvtColor(color_image, cv2.COLOR_RGB2BGR))

    # 3. Return dict to later create a dataframe
    q_values_serializable = None if q_values is None else np.asarray(q_values).tolist()
    q_value = q_values.max().item()
    action = q_values.argmax().item()

    return {
        "episode": episode,
        "step": step,
        "state_file": f"states/ep{episode:02d}_st{step:05d}.npy",
        "image_file": f"visuals/ep{episode:02d}_st{step:05d}.png",
        "action": action,
        'q_value': q_value,
        "importance": importance,
        "q_values": q_values_serializable
    }
