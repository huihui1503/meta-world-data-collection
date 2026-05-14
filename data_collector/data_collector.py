"""
collect_expert_trajectories.py
--------------------------------
Collect offline expert trajectories from a Meta-World MT1 task
and save them as a compressed NPZ dataset.

Usage:
    python collect_expert_trajectories.py \
        --task pick-place-v2 \
        --n_episodes 100 \
        --output expert_data.npz

Plug in your own policy by implementing `load_policy()` below.
"""
import gymnasium as gym
import argparse
import numpy as np
from pathlib import Path
from typing import Callable
from datetime import datetime
import shutil

import uuid

import metaworld
from metaworld.policies import ENV_POLICY_MAP
# from metaworld.envs import ALL_V3_ENVIRONMENTS_GOAL_OBSERVABLE


# ---------------------------------------------------------------------------
# 1.  PLUG IN YOUR POLICY HERE
# ---------------------------------------------------------------------------

def load_policy(task_name: str):
    return ENV_POLICY_MAP[task_name]().get_action


# ---------------------------------------------------------------------------
# 2.  COLLECTION LOGIC
# ---------------------------------------------------------------------------

def collect_trajectories(
    task_name: str,
    policy_fn: Callable,
    n_episodes: int,
    max_steps: int,
    splitting_ratio: float,
    success_only: bool,
    data_type:str,
    save_dir:str,
) -> dict:
    """Roll out policy_fn in the MT1 env and return a dataset dict."""
    def random_policy(obs):
        return env.action_space.sample()
    
    train_save_dir, test_save_dir = create_data_folder(
        save_dir=save_dir,
        task_name=task_name,
        data_type=data_type
        )

    # --- Build MT1 env ---
    env = gym.make(
        'Meta-World/MT1',
        env_name=task_name,
        render_mode="rgb_array",
        )

    # Load policy now that env is ready
    if policy_fn == None:
        policy_fn = random_policy

    episodes_collected = 0
    episodes_attempted = 0

    print(f"\nCollecting {n_episodes} episodes for task: {task_name}")
    print(f"  success_only={success_only}  max_steps={max_steps}\n")

    while episodes_collected < n_episodes:
        obs, _ = env.reset()
        ep_obs = []
        success = False
        total_reward = 0
        img = env.render()
        for step in range(max_steps):
            action = policy_fn(obs)
            _, reward, terminated, truncated, info = env.step(action)

            img = env.render()
            ep_obs.append(img)
            total_reward += reward

            if info.get("success", False):
                success = True

            if terminated or truncated:
                break

        episodes_attempted += 1

        if success_only and not success:
            print(f"  [attempt {episodes_attempted:4d}] FAILED  (skipped)", end="\r")
            continue

        # Accept episode
        episodes_collected += 1

        save_dir = train_save_dir if should_save_in_train_dir(
            episodes_collected,
            n_episodes,
            splitting_ratio) else test_save_dir
        
        save_npz(
            images=ep_obs,
            output_path=save_dir / create_file_name(total_reward, len(ep_obs)),
        )

        status = "SUCCESS" if success else "done"
        print(
            f"  [episode {episodes_collected:4d}/{n_episodes}] "
            f"{status}  len={len(ep_obs)}"
        )

    env.close()

    return


# ---------------------------------------------------------------------------
# 3.  SAVE + SUMMARY
# ---------------------------------------------------------------------------
def create_file_name(reward: int, length: int):
    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    uid = uuid.uuid4().hex[:22]
    filename = f"{timestamp}-{uid}-len{length}-rew{reward:.1f}.npz"
    return filename

def create_data_folder(save_dir: str, task_name: str, data_type: str):
    train_save_dir = Path(save_dir) / "train" / data_type /task_name
    test_save_dir = Path(save_dir)  / "test" / data_type /task_name

    train_save_dir.mkdir(parents=True, exist_ok=True)
    test_save_dir.mkdir(parents=True, exist_ok=True)
    return train_save_dir, test_save_dir

def save_npz(images: list, output_path: str):
    images_array = np.array(images, dtype=np.uint8)  # shape: (N, 480, 480, 3)

    np.savez_compressed(output_path, images=images_array)

def should_save_in_train_dir(
        episodes_collected: int,
        n_episodes: int,
        splitting_ratio: float,
) -> bool:
    if episodes_collected <= int(n_episodes * splitting_ratio):
        return True
    return False

# ---------------------------------------------------------------------------
# 4.  CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Collect MT1 expert trajectories.")
    parser.add_argument(
        "--task", type=str, default="pick-place-v2",
        help="Meta-World MT1 task name (default: pick-place-v2)"
    )
    parser.add_argument(
        "--n_episodes", type=int, default=100,
        help="Number of episodes to collect (default: 100)"
    )
    parser.add_argument(
        "--max_steps", type=int, default=500,
        help="Max steps per episode (default: 500)"
    )
    parser.add_argument(
        "--split_ratio", type=float, default=0.8,
        help="Max steps per episode (default: 500)"
    )
    parser.add_argument(
        "--success_only", action="store_true",
        help="Only save episodes where the task was completed successfully"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    dataset = collect_trajectories(
        task_name=args.task,
        policy_fn=load_policy(args.task),
        n_episodes=args.n_episodes,
        max_steps=args.max_steps,
        success_only=args.success_only,
        data_type="normal",
        save_dir="/scratch/cor54gyp/meta-world",
        splitting_ratio=args.split_ratio,
    )

    dataset = collect_trajectories(
        task_name=args.task,
        policy_fn=None,
        n_episodes=args.n_episodes,
        max_steps=args.max_steps,
        success_only=args.success_only,
        data_type="random",
        save_dir="/scratch/cor54gyp/meta-world",
        splitting_ratio=args.split_ratio,
    )