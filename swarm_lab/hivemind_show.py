"""
HIVEMIND LIGHT SHOW
A 12-drone swarm that flies through formations (ring, double helix, sphere,
heart, wave), lit up like a real drone light show.

The crazy part: drones randomly "lose signal" and fall. Nobody tells the
survivors. Each drone broadcasts a HEARTBEAT on the radio every tick; when a
drone's heartbeat goes quiet for HEARTBEAT_TIMEOUT seconds, the rest of the
swarm notices on its own, re-divides the formation among the survivors, and
keeps the show going.

Controls (click the 3D window first):
    K    knock out a random drone yourself
    N    skip to the next formation
    I    send something flying through the swarm (watch them part and close the gap)

Run:
    python3 hivemind_show.py                 # 12 drones, 120 s
    python3 hivemind_show.py --drones 24     # bigger swarm
    python3 hivemind_show.py --no-auto-fail  # only lose drones when you press K
"""
import argparse
import colorsys
import math
import random
import time

import numpy as np
import pybullet as p
from scipy.optimize import linear_sum_assignment

from gym_pybullet_drones.utils.enums import DroneModel
from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.utils.utils import sync

# ---------------- settings ----------------
FORMATION_SECONDS = 12     # how long each formation is held
TAKEOFF_SECONDS = 3
HEARTBEAT_TIMEOUT = 0.6    # seconds of silence before the swarm declares a drone lost
FAIL_EVERY = 9.0           # on average, one random signal loss every N seconds
MIN_SURVIVORS = 5          # auto-failures stop at this many drones
SAFE_DIST = 0.3            # personal space (meters)
PUSH = 1.5
SIDESTEP = 1.0
CARROT = 0.25              # how far ahead each drone aims
CENTER_Z = 1.4             # height of the middle of every formation

# Intruder: something flies straight through the swarm
INTRUDER_EVERY = 20        # seconds between fly-throughs (or press I)
INTRUDER_SPEED = 1.2       # meters per second
SENSE_R = 1.6              # a drone this close spots it and warns everyone by radio
AVOID_R = 1.0              # drones get out of the way inside this distance
DODGE = 1.2                # how hard they dodge


# ---------------- formations ----------------
# Each one takes how many drones are left (n) and the time (t) and returns
# n points. Because they're built for ANY n, losing drones just means the
# same shape gets drawn with fewer points: that's the self-healing.

def ring(n, t):
    r = max(1.0, n * 0.4 / (2 * math.pi))
    return [[r * math.cos(2 * math.pi * i / n + 0.3 * t),
             r * math.sin(2 * math.pi * i / n + 0.3 * t),
             CENTER_Z + 0.25 * math.sin(3 * (2 * math.pi * i / n) + 2 * t)]
            for i in range(n)]


def double_helix(n, t):
    pts = []
    for i in range(n):
        strand = i % 2
        k = i // 2
        per = max(1, (n + 1) // 2 - 1)
        frac = k / per
        a = frac * 1.5 * 2 * math.pi + strand * math.pi + 0.6 * t
        pts.append([1.0 * math.cos(a), 1.0 * math.sin(a), 0.5 + 1.8 * frac])
    return pts


def sphere(n, t):
    pts = []
    golden = math.pi * (3 - math.sqrt(5))
    r = max(1.0, math.sqrt(n * 0.6 ** 2 / (4 * math.pi)))
    for i in range(n):
        z = 1 - 2 * (i + 0.5) / n
        rad = math.sqrt(1 - z * z)
        a = golden * i + 0.4 * t
        pts.append([r * rad * math.cos(a), r * rad * math.sin(a), CENTER_Z + 0.3 + r * z])
    return pts


def heart(n, t):
    pts = []
    s = max(0.1, n * 0.42 / 102.2)   # the heart's outline is ~102 units long: keep ~0.42 m between drones
    spin = 0.35 * t
    for i in range(n):
        u = 2 * math.pi * i / n
        x = 16 * math.sin(u) ** 3
        z = 13 * math.cos(u) - 5 * math.cos(2 * u) - 2 * math.cos(3 * u) - math.cos(4 * u)
        # the curve's lowest point is z = -17, so lift it to sit 0.5 m off the ground
        pts.append([s * x * math.cos(spin), s * x * math.sin(spin), 0.5 + s * (z + 17)])
    return pts


def wave(n, t):
    cols = max(1, math.ceil(math.sqrt(n * 1.5)))
    rows = math.ceil(n / cols)
    gap = 0.5
    pts = []
    for i in range(n):
        r, c = divmod(i, cols)
        x = (c - (cols - 1) / 2) * gap
        y = (r - (rows - 1) / 2) * gap
        pts.append([x, y, CENTER_Z + 0.35 * math.sin(1.6 * x + 2.2 * t) * math.cos(1.2 * y + 1.1 * t)])
    return pts


FORMATIONS = [("RING", ring), ("DOUBLE HELIX", double_helix), ("SPHERE", sphere),
              ("HEART", heart), ("WAVE", wave)]


# ---------------- light show colors ----------------
def slot_color(name, k, n):
    if name == "HEART":
        return [1.0, 0.15 + 0.25 * (k % 2), 0.4, 1]
    if name == "DOUBLE HELIX":
        return [1.0, 0.85, 0.1, 1] if k % 2 else [0.9, 0.2, 1.0, 1]
    if name == "RING":
        return [0.1, 0.9, 1.0, 1]
    r, g, b = colorsys.hsv_to_rgb(k / max(n, 1), 0.9, 1.0)
    return [r, g, b, 1]


def paint(client, body, rgba):
    for link in range(-1, p.getNumJoints(body, physicsClientId=client)):
        p.changeVisualShape(body, link, rgbaColor=rgba, physicsClientId=client)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drones", type=int, default=12)
    ap.add_argument("--seconds", type=float, default=120)
    ap.add_argument("--no-auto-fail", action="store_true")
    ap.add_argument("--no-intruder", action="store_true",
                    help="no automatic fly-throughs (you can still press I)")
    ap.add_argument("--headless", action="store_true", help="no window (for testing)")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    random.seed(args.seed)
    gui = not args.headless
    N = args.drones

    # Start in a grid on the ground
    cols = math.ceil(math.sqrt(N))
    start = np.array([[(i % cols - (cols - 1) / 2) * 0.5,
                       (i // cols - (cols - 1) / 2) * 0.5, 0.1] for i in range(N)])

    env = CtrlAviary(drone_model=DroneModel.CF2X, num_drones=N, initial_xyzs=start,
                     pyb_freq=240, ctrl_freq=48, gui=gui, obstacles=False)
    client = env.getPyBulletClient()
    ids = env.DRONE_IDS
    ctrl = [DSLPIDControl(drone_model=DroneModel.CF2X) for _ in range(N)]
    action = np.zeros((N, 4))
    dt = env.CTRL_TIMESTEP

    if gui:
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=client)
        p.resetDebugVisualizerCamera(cameraDistance=6.5, cameraYaw=35, cameraPitch=-22,
                                     cameraTargetPosition=[0, 0, 1.3], physicsClientId=client)
    hud = {"title": -1, "status": -1}

    # The intruder: a glowing orange ball (no collision, so it can't knock drones)
    ball_shape = p.createVisualShape(p.GEOM_SPHERE, radius=0.2, rgbaColor=[1, 0.5, 0, 1],
                                     physicsClientId=client)
    ball = p.createMultiBody(baseMass=0, baseVisualShapeIndex=ball_shape,
                             basePosition=[0, 0, -10], physicsClientId=client)

    def show(key, text, pos, color, size):
        if not gui:
            return
        hud[key] = p.addUserDebugText(text, pos, textColorRGB=color, textSize=size,
                                      replaceItemUniqueId=hud[key], physicsClientId=client)

    def log(msg):
        print(f"[{t:5.1f}s] {msg}", flush=True)

    # Swarm state
    actually_flying = [True] * N           # ground truth: is its radio still on?
    last_heard = [0.0] * N                 # when each drone's heartbeat was last heard
    known_alive = list(range(N))           # who the SWARM thinks is alive
    slot_of = {}                           # drone -> its spot in the formation
    form_idx, form_start = 0, TAKEOFF_SECONDS
    next_fail = TAKEOFF_SECONDS + random.expovariate(1 / FAIL_EVERY)
    status_until = 0.0
    collisions_close = 0
    crashes = 0
    intruder_pos = None          # where it is right now (None = not flying)
    intruder_vel = None
    spotted = False              # has any drone seen it yet?
    next_intruder = TAKEOFF_SECONDS + 8
    gap_watch = None             # when the intruder left; we time how fast the gap closes
    min_clearance = float("inf")
    heal_times = []

    def assign(t):
        """Give every known-alive drone a spot, so total travel is as short as possible."""
        nonlocal slot_of
        name, fn = FORMATIONS[form_idx]
        spots = np.array(fn(len(known_alive), t))
        here = np.array([obs[j][0:3] for j in known_alive])
        cost = np.linalg.norm(here[:, None, :] - spots[None, :, :], axis=2)
        rows, cols_ = linear_sum_assignment(cost)
        slot_of = {known_alive[r]: c for r, c in zip(rows, cols_)}
        if gui:
            for j, k in slot_of.items():
                paint(client, ids[j], slot_color(name, k, len(known_alive)))

    def knock_out(reason):
        candidates = [j for j in range(N) if actually_flying[j]]
        if len(candidates) <= 1:
            return
        victim = random.choice(candidates)
        actually_flying[victim] = False
        if gui:
            paint(client, ids[victim], [1, 0, 0, 1])
        log(f"Drone {victim} lost signal ({reason}). The swarm hasn't noticed yet...")

    def launch_intruder():
        nonlocal intruder_pos, intruder_vel, spotted, gap_watch
        side = random.choice([-1, 1])
        a = random.uniform(-0.4, 0.4)                     # come in at a slight angle
        d = np.array([-side * math.cos(a), -side * math.sin(a), 0.0])
        intruder_pos = np.array([0.0, 0.0, CENTER_Z + 0.2]) - d * 6
        intruder_pos[1] += random.uniform(-0.4, 0.4)
        intruder_vel = d * INTRUDER_SPEED
        spotted, gap_watch = False, None
        log("Something is flying toward the swarm...")

    START = time.time()
    obs, *_ = env.step(action)
    steps = int(args.seconds * env.CTRL_FREQ)
    for step in range(steps):
        t = step * dt

        # ---- controls ----
        if gui:
            keys = p.getKeyboardEvents(physicsClientId=client)
            if ord('k') in keys and keys[ord('k')] & p.KEY_WAS_TRIGGERED:
                knock_out("you pressed K")
            if ord('n') in keys and keys[ord('n')] & p.KEY_WAS_TRIGGERED and t > TAKEOFF_SECONDS:
                form_start = t - FORMATION_SECONDS
            if (ord('i') in keys and keys[ord('i')] & p.KEY_WAS_TRIGGERED
                    and t > TAKEOFF_SECONDS and intruder_pos is None):
                launch_intruder()

        # ---- automatic fly-through ----
        if (not args.no_intruder and intruder_pos is None and t >= next_intruder):
            launch_intruder()
            next_intruder = t + INTRUDER_EVERY

        # ---- move the intruder; the first drone to see it warns everyone ----
        if intruder_pos is not None:
            intruder_pos = intruder_pos + intruder_vel * dt
            p.resetBasePositionAndOrientation(ball, intruder_pos.tolist(), [0, 0, 0, 1],
                                              physicsClientId=client)
            if not spotted:
                for j in known_alive:
                    if np.linalg.norm(obs[j][0:3] - intruder_pos) < SENSE_R:
                        spotted = True
                        log(f"Drone {j} spotted it! Warning the swarm by radio.")
                        show("status", "INCOMING!  swarm is parting", [-2.5, 0, 3.2],
                             [1, 0.6, 0], 1.6)
                        status_until = t + 3
                        break
            for j in known_alive:
                min_clearance = min(min_clearance, np.linalg.norm(obs[j][0:3] - intruder_pos))
            if np.linalg.norm(intruder_pos[:2]) > 6.5 and np.dot(intruder_pos, intruder_vel) > 0:
                intruder_pos = None                       # it's gone; now time the healing
                p.resetBasePositionAndOrientation(ball, [0, 0, -10], [0, 0, 0, 1],
                                                  physicsClientId=client)
                gap_watch = t

        # ---- random signal loss ----
        if (not args.no_auto_fail and t >= next_fail
                and sum(actually_flying) > MIN_SURVIVORS):
            knock_out("random")
            next_fail = t + random.expovariate(1 / FAIL_EVERY)

        # ---- CRASH CHECK: a flying drone that hit the ground is out too ----
        if t > TAKEOFF_SECONDS + 1:
            for j in range(N):
                if actually_flying[j] and obs[j][2] < 0.12:
                    actually_flying[j] = False
                    crashes += 1
                    if gui:
                        paint(client, ids[j], [1, 0, 0, 1])
                    log(f"Drone {j} CRASHED during {FORMATIONS[form_idx][0]}!")

        # ---- RADIO: drones that are still on broadcast position + heartbeat ----
        positions = [obs[j][0:3] for j in range(N)]
        for j in range(N):
            if actually_flying[j]:
                last_heard[j] = t

        # ---- HEARTBEAT CHECK: who has gone quiet? ----
        lost = [j for j in known_alive if t - last_heard[j] > HEARTBEAT_TIMEOUT]
        if lost:
            known_alive = [j for j in known_alive if j not in lost]
            log(f"Heartbeat missing from drone(s) {lost}! "
                f"Re-forming with {len(known_alive)} survivors.")
            show("status", f"LOST CONTACT: drone {', '.join(map(str, lost))}  "
                           f"->  re-forming with {len(known_alive)}",
                 [-2.5, 0, 3.2], [1, 0.3, 0.3], 1.6)
            status_until = t + 4
            if t >= TAKEOFF_SECONDS:
                assign(t)
        elif status_until and t > status_until:
            show("status", " ", [-2.5, 0, 3.2], [1, 1, 1], 1.6)
            status_until = 0.0

        # ---- next formation? ----
        if t >= TAKEOFF_SECONDS and (not slot_of or t - form_start >= FORMATION_SECONDS):
            if slot_of:
                form_idx = (form_idx + 1) % len(FORMATIONS)
            form_start = t
            assign(t)
            name = FORMATIONS[form_idx][0]
            log(f"Formation: {name} ({len(known_alive)} drones)")
            show("title", f"HIVEMIND  |  {name}  |  {len(known_alive)}/{N} drones",
                 [-2.5, 0, 3.6], [0.2, 1, 1], 2.0)

        # ---- each drone decides ----
        if t >= TAKEOFF_SECONDS:
            spots = FORMATIONS[form_idx][1](len(known_alive), t)
        for j in range(N):
            if not actually_flying[j]:
                action[j] = np.zeros(4)            # radio dead = motors dead
                continue
            me = positions[j]
            if t < TAKEOFF_SECONDS or j not in slot_of:
                goal = np.array([start[j][0], start[j][1], 1.0])
            else:
                goal = np.array(spots[slot_of[j]])

            to_goal = goal - me
            d = np.linalg.norm(to_goal)
            if d > CARROT:
                to_goal = to_goal / d * CARROT
            target = me + to_goal

            # personal space + keep right (only from drones we can still hear)
            for k in known_alive:
                if k == j:
                    continue
                away = me - positions[k]
                gap = np.linalg.norm(away)
                if 1e-6 < gap < SAFE_DIST:
                    if gap < 0.12:
                        collisions_close += 1
                    # push grows FAST as drones get closer (doubles from 25 cm to 20 cm,
                    # doubles again by 15 cm), so "back off" always beats "go to my spot"
                    strength = 0.3 * (SAFE_DIST / gap - 1)
                    target = target + away / gap * strength * PUSH
                    hl = math.hypot(to_goal[0], to_goal[1])
                    if hl > 0.01:
                        right = np.array([to_goal[1], -to_goal[0], 0]) / hl
                        target = target + right * strength * SIDESTEP

            # DODGE: if the swarm knows about the intruder, get out of its way.
            # Each drone still remembers its formation spot, so once it passes,
            # they drift back and the gap closes on its own.
            if spotted and intruder_pos is not None:
                away = me - intruder_pos
                gap = np.linalg.norm(away)
                if 1e-6 < gap < AVOID_R:
                    strength = min(DODGE * (AVOID_R / gap - 1), 1.0)
                    target = target + away / gap * strength

            # never ask for a crazy jump in one tick
            step_vec = target - me
            step_len = np.linalg.norm(step_vec)
            if step_len > 0.6:
                target = me + step_vec / step_len * 0.6

            target[2] = max(target[2], 0.3)
            action[j], _, _ = ctrl[j].computeControlFromState(
                control_timestep=dt, state=obs[j], target_pos=target,
                target_rpy=np.zeros(3))

        # ---- has the gap closed? (everyone back within 25 cm of their spot) ----
        if gap_watch is not None and slot_of and t >= TAKEOFF_SECONDS:
            errs = [np.linalg.norm(positions[j] - np.array(spots[slot_of[j]]))
                    for j in known_alive if j in slot_of]
            if errs and np.mean(errs) < 0.25:
                heal_times.append(t - gap_watch)
                log(f"Gap closed! Formation healed {t - gap_watch:.1f} s after it passed.")
                show("status", f"GAP CLOSED in {t - gap_watch:.1f} s", [-2.5, 0, 3.2],
                     [0.3, 1, 0.3], 1.6)
                status_until = t + 3
                gap_watch = None
            elif t - gap_watch > 10:
                gap_watch = None

        obs, *_ = env.step(action)
        if gui:
            sync(step, START, dt)

    # ---- report ----
    flying = [j for j in range(N) if actually_flying[j]]
    errs = []
    if slot_of:
        spots = FORMATIONS[form_idx][1](len(known_alive), t)
        errs = [np.linalg.norm(obs[j][0:3] - np.array(spots[slot_of[j]]))
                for j in known_alive if j in slot_of]
    print(f"\nShow over: {len(flying)}/{N} drones still flying, "
          f"{crashes} crashed, "
          f"avg distance from formation spot {np.mean(errs) if errs else float('nan'):.2f} m, "
          f"near-misses {collisions_close}")
    if heal_times:
        print(f"Fly-throughs healed: {len(heal_times)}, average {np.mean(heal_times):.1f} s, "
              f"closest any drone got to the intruder: {min_clearance:.2f} m")
    env.close()


if __name__ == "__main__":
    main()
