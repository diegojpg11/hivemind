"""
Train the swarm's search brain with reinforcement learning (PPO).

    python3 train.py                                    # 2,000,000 steps
    python3 train.py --steps 500000                     # quicker run
    python3 train.py --resume models/swarm_ppo.zip --steps 1000000   # keep going

Every so often it flies 100 test missions and prints how it's doing next to
the lawnmower's score. The best brain so far is saved to models/best_model.zip,
and a snapshot of every stage goes to models/snapshots/ so you can fly an
early (dumb) brain and a late (smart) one in Gazebo and compare:
    python3 swarm_ai_search.py --model models/snapshots/step_0050000.zip
"""
import argparse
import os

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from search_env import SwarmVecEnv, SearchWorld, run_missions
from grid_cnn import GridCNN

TEST_MISSIONS = 100


def score(found_at, max_steps):
    """Average steps to find the hiker (a miss counts as the full time)."""
    return np.where(np.isfinite(found_at), found_at, max_steps).mean()


class MissionEval(BaseCallback):
    def __init__(self, every, baseline):
        super().__init__()
        self.every, self.baseline, self.best = every, baseline, np.inf
        self.next = every

    def _on_step(self):
        if self.num_timesteps < self.next:
            return True
        self.next += self.every
        # Snapshot of the brain at this stage, to fly in Gazebo later and see
        # how it improved (e.g. models/snapshots/step_0100000.zip)
        self.model.save(f"models/snapshots/step_{self.num_timesteps:07d}")
        f, max_steps = run_missions("ai", TEST_MISSIONS, model=self.model)
        s = score(f, max_steps)
        tag = ""
        if s < self.best:
            self.best = s
            self.model.save("models/best_model")
            tag = "  <- new best, saved"
        print(f"[test] {self.num_timesteps:>9,} steps | found "
              f"{np.isfinite(f).mean() * 100:5.1f}% | avg steps to find "
              f"{s:5.1f} (lawnmower {self.baseline:.1f}){tag}", flush=True)
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2_000_000)
    ap.add_argument("--worlds", type=int, default=16,
                    help="search missions running in parallel while training")
    ap.add_argument("--resume", default=None)
    args = ap.parse_args()

    os.makedirs("models/snapshots", exist_ok=True)
    env = SwarmVecEnv(num_worlds=args.worlds)
    world = SearchWorld()

    f, max_steps = run_missions("lawnmower", TEST_MISSIONS)
    baseline = score(f, max_steps)
    print(f"Lawnmower baseline: avg {baseline:.1f} steps to find the hiker")

    if args.resume:
        model = PPO.load(args.resume, env=env)
        print(f"Resuming from {args.resume}")
    else:
        model = PPO(
            "MlpPolicy", env,
            n_steps=256, batch_size=2048, n_epochs=6,
            learning_rate=3e-4, gamma=0.97, gae_lambda=0.95,
            ent_coef=0.01,
            policy_kwargs=dict(
                features_extractor_class=GridCNN,
                features_extractor_kwargs=dict(channels=3, size=world.win),
                net_arch=[128],
            ),
            verbose=0,
        )
    model.learn(total_timesteps=args.steps,
                callback=MissionEval(every=50_000, baseline=baseline),
                reset_num_timesteps=not args.resume)
    model.save("models/swarm_ppo")
    print("Saved trained brain to models/swarm_ppo.zip "
          "(best version: models/best_model.zip)")


if __name__ == "__main__":
    main()
