# Swarm Search AI

A drone swarm that **learns** how to find a lost hiker, trained with
reinforcement learning and flown in a PX4 + Gazebo simulation.

## The idea

Search and rescue teams don't search blindly. They start from a
*probability map*: the hiker is most likely near their last known position.
A classic lawnmower sweep ignores that map and covers everything evenly. This
project trains a swarm policy that uses the map, sending drones to the most
likely areas first while keeping them spread out.

## How it works

1. **Fast 2D training world** (`search_env.py`): a 20x20 grid, 3 drones, a
   hidden hiker drawn from a random probability map. Each drone sees a 3x3
   area below it. Thousands of missions run per second.
2. **Training** (`train.py`): PPO (Stable-Baselines3) controls all three
   drones from one shared view of the map. Reward = probability searched,
   plus a bonus for finding the hiker, minus a small time penalty.
3. **Evaluation** (`evaluate.py`): the AI and the lawnmower fly the same
   1,000 missions, and the results are charted.
4. **Deployment** (`swarm_ai_search.py`): the trained policy drives three
   PX4 drones in Gazebo through ROS 2, with each grid cell mapped to 2 m.
   A person model is placed in the world at the hidden hiker's spot.
5. **Vision** (`vision.py`, `--vision`): each drone has a downward camera
   whose video is bridged into ROS 2. YOLO scans every feed a few times a
   second, and the mission only ends when a camera actually sees a person.
   The frame is saved with the detection box drawn on it.
6. **Locating the hiker**: the center of YOLO's box is projected onto the
   ground using a pinhole camera model, the drone's real position, height
   and heading from PX4, and the camera's lens info. Sightings are averaged
   (weighted by confidence) while the spotting drone flies over to hover
   above the hiker. A red flag is planted at the estimate, the other drones
   land, and the error against the hiker's true position is reported.

Two AIs, two jobs: the RL policy decides *where* to look, and YOLO decides
*what* the cameras are seeing.

## Results (1,000 test missions, 3 drones)

| Method | Hiker found | Median time | Average time |
|---|---|---|---|
| Lawnmower sweep | 100% | 26 steps | 26.4 steps |
| Learned swarm (PPO) | 97.8% | **15 steps** | **19.7 steps** |

The learned swarm finds the hiker **26% faster on average** (42% faster at
the median) by heading for the most likely areas first. Its weakness: in
about 2% of missions it misses a hiker in a low-probability corner, where the
lawnmower's exhaustive sweep eventually gets them. With 5 drones (never seen
in training) the same brain still finds 99% of hikers and ties the
lawnmower, showing it generalizes to new swarm sizes.

![results](results.png)

## Tech

Python, PyTorch, Stable-Baselines3, Gymnasium, YOLO (Ultralytics), ROS 2 Jazzy, PX4, Gazebo
Harmonic, uXRCE-DDS.

## Quick start

```bash
bash run_all.sh             # one command: drones, bridges, viewer, AI + YOLO search
bash stop_all.sh            # shut everything down
```

Or step by step:

```bash
python3 train.py            # train (saves models/best_model.zip)
python3 evaluate.py         # AI vs lawnmower, writes results.png
python3 swarm_ai_search.py  # fly it in Gazebo (drones + agent running)
bash start_camera_bridge.sh             # window A: camera video into ROS 2
python3 swarm_ai_search.py --vision     # window B: search with YOLO eyes
```
