import time
import random
import numpy as np
import pybullet as p
from gym_pybullet_drones.utils.enums import DroneModel
from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.utils.utils import sync

NUM_DRONES = 8
SPACING = 0.6        # meters between drones (more than SAFE_DIST, so they are not always shoving)
HOVER_HEIGHT = 1.0   # meters
SECONDS = 30
SAFE_DIST = 0.5      # personal space between drones
PUSH = 1.5           # how hard drones push each other
SIDESTEP = 1.5       # how hard drones slide right to pass each other
CARROT = 0.3         # how far ahead of itself each drone aims

BALL_START = 5       # seconds before the ball shows up (set to 100 to turn the balls off)
BALL_SPEED = 1.0     # meters per second
DODGE_DIST = 0.8     # drones closer than this to the ball get out of the way
DODGE_PUSH = 1.5     # how hard they dodge

KNOCKOUT_TIME = 10   # seconds in, one random drone loses power

start_positions = []
for i in range(NUM_DRONES):
    start_positions.append([i * SPACING, 0, 0.1])
start_positions = np.array(start_positions)

alive = [True] * NUM_DRONES                 # who is still flying
line_length = (NUM_DRONES - 1) * SPACING    # how long the line is

env = CtrlAviary(drone_model=DroneModel.CF2X, num_drones=NUM_DRONES,
                 initial_xyzs=start_positions, gui=True, obstacles=False)
ctrl = [DSLPIDControl(drone_model=DroneModel.CF2X) for _ in range(NUM_DRONES)]
action = np.zeros((NUM_DRONES, 4))

# THE BALL: an orange sphere that flies through the middle of the line
client = env.getPyBulletClient()
ball_look = p.createVisualShape(p.GEOM_SPHERE, radius=0.15, rgbaColor=[1, 0.5, 0, 1],
                                physicsClientId=client)
ball = p.createMultiBody(baseMass=0, baseVisualShapeIndex=ball_look,
                         basePosition=[0, 0, -5], physicsClientId=client)
middle_x = (NUM_DRONES - 1) * SPACING / 2      # the center of the line
ball_y = -3.0                                  # starts 3 m to one side

# BALL 2: same orange look, its own body, starts on the opposite side
ball2 = p.createMultiBody(baseMass=0, baseVisualShapeIndex=ball_look,
                          basePosition=[0, 0, -5], physicsClientId=client)
ball2_y = 3.0

START = time.time()
for step in range(int(SECONDS * env.CTRL_FREQ)):
    obs, reward, terminated, truncated, info = env.step(action)
    seconds = step / env.CTRL_FREQ

    # RADIO: every drone announces where it is
    positions = []
    for k in range(NUM_DRONES):
        positions.append(obs[k][0:3])

    # LOSE POWER: at KNOCKOUT_TIME, a random drone's motors cut out
    if step == int(KNOCKOUT_TIME * env.CTRL_FREQ):
        victim = random.randint(0, NUM_DRONES - 1)
        alive[victim] = False
        print(f"Drone {victim} lost power! The rest are spreading out to cover the line.")

    # SURVIVORS: a list of the drones still flying
    survivors = []
    for d in range(NUM_DRONES):
        if alive[d]:
            survivors.append(d)

    # MOVE THE BALLS: after BALL_START, they fly across; when past, they start over
    if seconds > BALL_START:
        ball_y = ball_y + BALL_SPEED / env.CTRL_FREQ
        if ball_y > 3:
            ball_y = -3.0
        ball2_y = ball2_y - BALL_SPEED / env.CTRL_FREQ   # ball 2 flies the other way
        if ball2_y < -3:
            ball2_y = 3.0
    ball_pos = np.array([middle_x, ball_y, HOVER_HEIGHT])
    p.resetBasePositionAndOrientation(ball, ball_pos, [0, 0, 0, 1], physicsClientId=client)
    ball2_pos = np.array([middle_x + 1.5, ball2_y, HOVER_HEIGHT])   # crosses nearer one end
    p.resetBasePositionAndOrientation(ball2, ball2_pos, [0, 0, 0, 1], physicsClientId=client)

    for j in range(NUM_DRONES):
        if not alive[j]:
            action[j] = np.zeros(4)               # motors off: it falls
            continue

        me = positions[j]
        # RE-ALIGN: spread the survivors evenly over the whole line
        spot = survivors.index(j)                 # am I the 1st, 2nd, 3rd... drone still flying?
        new_spacing = line_length / (len(survivors) - 1)
        goal = np.array([spot * new_spacing, 0, HOVER_HEIGHT])

        # CARROT: aim a short way toward my spot
        to_goal = goal - me
        dist = np.linalg.norm(to_goal)
        if dist > CARROT:
            to_goal = to_goal / dist * CARROT
        target = me + to_goal

        # PERSONAL SPACE: push away from close neighbors, and keep right
        for k in range(NUM_DRONES):
            if k == j:
                continue
            away = me - positions[k]
            gap = np.linalg.norm(away)
            if gap < SAFE_DIST:
                target = target + away / gap * (SAFE_DIST - gap) * PUSH
                heading = goal - me
                heading_len = np.hypot(heading[0], heading[1])
                if heading_len > 0.01:
                    right = np.array([heading[1], -heading[0], 0]) / heading_len
                    target = target + right * (SAFE_DIST - gap) * SIDESTEP

        # DODGE: same push idea as personal space, but away from each ball
        for b in [ball_pos, ball2_pos]:
            away = me - b
            away[2] = 0                        # dodge sideways only, not up or down
            gap = np.linalg.norm(away)
            if gap < DODGE_DIST:
                target = target + away / gap * (DODGE_DIST - gap) * DODGE_PUSH

        target[2] = max(target[2], 0.3)       # never aim into the ground
        action[j], _, _ = ctrl[j].computeControlFromState(
            control_timestep=env.CTRL_TIMESTEP, state=obs[j],
            target_pos=target, target_rpy=np.zeros(3))
    env.render()
    sync(step, START, env.CTRL_TIMESTEP)
env.close()
