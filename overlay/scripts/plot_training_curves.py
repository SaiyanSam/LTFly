import os
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

curriculum_run = "logs/rsl_rl/quadcopter_direct/2026-05-20_11-57-58"
direct_run = "logs/rsl_rl/quadcopter_direct/2026-05-31_17-46-17"

output_dir = "paper_figures"
os.makedirs(output_dir, exist_ok=True)

def load_scalar_by_order(run_dir, scalar_tag):
    ea = EventAccumulator(run_dir)
    ea.Reload()

    if scalar_tag not in ea.Tags()["scalars"]:
        print(f"[WARNING] Missing scalar: {scalar_tag}")
        print("Available scalars:")
        for s in ea.Tags()["scalars"]:
            print(" ", s)
        return None, None

    events = ea.Scalars(scalar_tag)
    values = [e.value for e in events]
    iterations = list(range(len(values)))

    return iterations, values

scalar_configs = [
    ("Train/mean_reward", "Mean Reward", "reward_curve.png"),
    ("Train/mean_episode_length", "Episode Length", "episode_length_curve.png"),
    ("Curriculum/episode_success_rate", "Success Rate", "success_curve.png"),
]

for scalar_tag, ylabel, save_name in scalar_configs:
    c_x, c_y = load_scalar_by_order(curriculum_run, scalar_tag)
    d_x, d_y = load_scalar_by_order(direct_run, scalar_tag)

    if c_x is None or d_x is None:
        continue

    plt.figure(figsize=(7, 5))
    plt.plot(c_x, c_y, label="Curriculum PPO")
    plt.plot(d_x, d_y, label="Direct PPO")

    plt.xlabel("Training Iteration")
    plt.ylabel(ylabel)
    plt.title(f"{ylabel} vs Training Iteration")
    plt.legend()
    plt.grid(True)

    save_path = os.path.join(output_dir, save_name)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {save_path}")

print("Done.")
