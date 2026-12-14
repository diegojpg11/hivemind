"""
Compare the trained AI against the classic lawnmower search.

    python3 evaluate.py                          # uses models/best_model.zip
    python3 evaluate.py --drones 5               # same brain, bigger swarm!

Both fly the same 1,000 random search missions, and a chart of how fast each
one finds the hiker is saved to results.png.
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from search_env import run_missions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/best_model.zip")
    ap.add_argument("--episodes", type=int, default=1000)
    ap.add_argument("--drones", type=int, default=3)
    args = ap.parse_args()

    results = {"Lawnmower": run_missions("lawnmower", args.episodes,
                                         num_drones=args.drones)}
    if os.path.exists(args.model):
        from stable_baselines3 import PPO
        import grid_cnn  # noqa: F401  (needed to load the brain)
        model = PPO.load(args.model)
        results["AI (shared brain)"] = run_missions(
            "ai", args.episodes, model=model, num_drones=args.drones)
    else:
        print(f"No trained model at {args.model}, showing lawnmower only.")

    print(f"\n{args.drones} drones, {args.episodes} missions")
    print(f"{'Method':<20}{'Found':>8}{'Median steps':>15}{'Avg steps*':>13}")
    for name, (f, max_steps) in results.items():
        capped = np.where(np.isfinite(f), f, max_steps)
        print(f"{name:<20}{np.isfinite(f).mean() * 100:>7.1f}%"
              f"{np.median(capped):>15.1f}{capped.mean():>13.1f}")
    print("* missions where the hiker wasn't found count as the full time limit")

    if len(results) == 2:
        mow = np.where(np.isfinite(results["Lawnmower"][0]),
                       results["Lawnmower"][0], results["Lawnmower"][1]).mean()
        ai = np.where(np.isfinite(results["AI (shared brain)"][0]),
                      results["AI (shared brain)"][0],
                      results["AI (shared brain)"][1]).mean()
        print(f"\nThe AI finds the hiker {100 * (1 - ai / mow):.0f}% faster on average.")

    plt.figure(figsize=(8, 5))
    for name, (f, max_steps) in results.items():
        t = np.arange(max_steps + 1)
        plt.plot(t, [(f <= s).mean() * 100 for s in t], label=name, lw=2.5)
    plt.xlabel("Time (steps)")
    plt.ylabel("Hikers found (%)")
    plt.title(f"Swarm search with {args.drones} drones: learned vs. lawnmower")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("results.png", dpi=150)
    print("Saved chart to results.png")


if __name__ == "__main__":
    main()
