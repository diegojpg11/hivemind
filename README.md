# Hivemind: Autonomous Drone Swarm

It started with a **hike model**: an AI that sends 3 drones to find a missing hiker.
That led to **Hivemind**, a lineup of drones that fly with no leader, dodge
obstacles and re-form on their own when one goes down.

## 1. The hike model (`swarm_rl/`)

- A hiker is hidden somewhere likely, near their last known position.
- 3 drones share one AI brain, trained with reinforcement learning (PPO), and split up the search.
- Each drone's camera runs YOLO. When one spots the hiker, it locks on.
- Over 1,000 missions it beat a standard back-and-forth "lawnmower" sweep.
- Runs on PX4 drones in Gazebo.

```bash
cd swarm_rl
bash run_all.sh      # start the search
bash stop_all.sh     # stop everything
```

## 2. What it led to: the Hivemind drone lineup (`swarm_lab/`)

- **`swarm.py`**: 8 drones in a line keep their spacing, pass each other and dodge flying balls.
- **`swarm_knockout.py`**: one drone loses power and the rest spread out to fill the gap.
- **`hivemind_show.py`**: a 12-drone light show (ring, helix, sphere, heart, wave) that re-forms when drones drop out.

```bash
cd swarm_lab
python3 hivemind_show.py   # K = knock out a drone, N = next shape, I = throw something
```

## Built with

Windows 11 + WSL2 (Ubuntu 24.04) · ROS 2 Jazzy · PX4 · Gazebo Harmonic · PyTorch · Stable-Baselines3 · YOLO · PyBullet
