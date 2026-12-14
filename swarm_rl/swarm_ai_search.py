#!/usr/bin/env python3
"""
Fly the trained AI in Gazebo.

The AI's 2D search world is mapped onto real space: every grid cell is
CELL_SIZE meters. Each "step", the AI picks a move for every drone, this
script turns those into positions, and the PX4 drones fly there. A hiker is
placed using the same probability map the AI sees (and a person model is put
in Gazebo at that spot so you can see them), and the run ends when a drone's
camera footprint covers them.

Run with the 3 drones and MicroXRCEAgent already running:
    python3 swarm_ai_search.py                       # random mission
    python3 swarm_ai_search.py --mission 7           # replay mission #7
    python3 swarm_ai_search.py --policy lawnmower    # fly the baseline instead
    python3 swarm_ai_search.py --hiker -16 36        # hide the hiker yourself
    python3 swarm_ai_search.py --vision              # find him with YOLO + cameras
"""
import argparse
import math
import threading

import rclpy
from rclpy.node import Node
from rclpy.qos import (QoSProfile, ReliabilityPolicy, DurabilityPolicy,
                       HistoryPolicy, qos_profile_sensor_data)
from px4_msgs.msg import (OffboardControlMode, TrajectorySetpoint,
                          VehicleCommand, VehicleLocalPosition)

from search_env import SearchWorld, LawnmowerPolicy, ai_actions
from gazebo_world import spawn_hiker, place_marker, clear_marker

RATE_HZ = 10
CELL_SIZE = 2.0          # meters per grid cell (matches the 2 m drone spacing)
STEP_SECONDS = 1.5       # how long the drones get to fly one cell
TAKEOFF_SECONDS = 8.0
# Different heights so two drones in the same cell can't collide. Kept fairly
# low so a person is big enough in the picture for YOLO.
ALTITUDES = [-4.0, -5.5, -7.0]   # negative = up
LOCK_SECONDS = 15.0      # how long to hover over the hiker refining his spot


class Drone:
    def __init__(self, node, instance, qos):
        self.sys_id = instance + 1
        ns = f"/uav_{instance}/fmu/in"
        self.mode_pub = node.create_publisher(OffboardControlMode, f"{ns}/offboard_control_mode", qos)
        self.sp_pub = node.create_publisher(TrajectorySetpoint, f"{ns}/trajectory_setpoint", qos)
        self.cmd_pub = node.create_publisher(VehicleCommand, f"{ns}/vehicle_command_v1", qos)

    def heartbeat(self, ts):
        m = OffboardControlMode()
        m.position = True
        m.timestamp = ts
        self.mode_pub.publish(m)

    def go_to(self, ts, pos, yaw=0.0):
        m = TrajectorySetpoint()
        m.position = [float(p) for p in pos]
        m.yaw = float(yaw)     # which way the drone (and its camera) faces
        m.timestamp = ts
        self.sp_pub.publish(m)

    def command(self, ts, cmd, p1=0.0, p2=0.0):
        m = VehicleCommand()
        m.command, m.param1, m.param2 = cmd, float(p1), float(p2)
        m.target_system, m.target_component = self.sys_id, 1
        m.source_system, m.source_component = 1, 1
        m.from_external = True
        m.timestamp = ts
        self.cmd_pub.publish(m)


class AISearch(Node):
    def __init__(self, args):
        super().__init__("swarm_ai_search")
        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         history=HistoryPolicy.KEEP_LAST, depth=1)

        self.env = SearchWorld()
        self.env.reset(seed=args.mission)
        self.drones = [Drone(self, i + 1, qos) for i in range(self.env.n)]
        self.start_cells = self.env.pos.copy()

        if args.policy == "ai":
            from stable_baselines3 import PPO
            import grid_cnn  # noqa: F401  (needed to load the brain)
            self.model = PPO.load(args.model)
            self.mower = None
        else:
            self.model = None
            self.mower = LawnmowerPolicy(self.env)

        if args.hiker is not None:
            # Hide the hiker by hand: meters north and east of drone 1's start
            north, east = args.hiker
            col = int(round(north / CELL_SIZE)) + self.start_cells[0][1]
            row = self.start_cells[0][0] - int(round(east / CELL_SIZE))
            s = self.env.size
            self.env.target = [min(max(row, 0), s - 1), min(max(col, 0), s - 1)]

        hr, hc = self.env.target
        n, e = self.cell_to_world(hr, hc)
        self.get_logger().info(
            f"Mission {args.mission}: hidden hiker at {n:.0f} m north, {e:.0f} m east "
            f"of drone 1's start. Searching with: {args.policy}")
        spawn_hiker(e, n, log=self.get_logger().info)
        self.hiker_spot = (n, e)

        # Where each drone REALLY is, straight from PX4
        self.positions = [None] * self.env.n
        for i in range(self.env.n):
            self.create_subscription(
                VehicleLocalPosition,
                f"/uav_{i + 1}/fmu/out/vehicle_local_position_v1",
                lambda msg, i=i: self._on_position(i, msg),
                qos_profile_sensor_data)

        # Real eyes: YOLO on the drone cameras decides when he's found
        self.spotter = None
        self.math_found_step = None
        self.lock_start = None       # when we started hovering over the hiker
        self.chaser = None           # which drone goes to mark the spot
        self.marking = False         # chaser hovering, others landed
        self.chaser_target = None
        self.chaser_yaw = 0.0
        self.tilt = args.camera_tilt
        # Each drone faces the way it's flying, so its camera looks ahead
        self.yaws = [0.0] * self.env.n
        if args.vision:
            from vision import Spotter
            clear_marker()
            self.spotter = Spotter(self, num_drones=self.env.n,
                                   pose_fn=self.drone_pose,
                                   tilt_deg=self.tilt)
            self.get_logger().info(
                f"Camera tilted {self.tilt:.0f} degrees below the horizon")
            self.create_timer(5.0, self.camera_check)

        self.tick = 0
        self.armed = False
        self.done = False
        self.search_start = None
        self.last_step_time = None
        self.create_timer(1.0 / RATE_HZ, self.loop)

    # Grid layout: drones start on the bottom row side by side. Grid columns
    # run north (matching the Gazebo spawn line), grid rows run east.
    def cell_to_world(self, row, col):
        north = (col - self.start_cells[0][1]) * CELL_SIZE
        east = (self.start_cells[0][0] - row) * CELL_SIZE
        return north, east

    def spawn_north(self, i):
        return self.cell_to_world(*self.start_cells[i])[0]

    def local_target(self, i, row, col):
        """Grid cell -> drone i's own frame (it starts 2*i m north)."""
        north, east = self.cell_to_world(row, col)
        return self.world_to_local(i, north, east)

    def world_to_local(self, i, north, east):
        return [north - self.spawn_north(i), east, ALTITUDES[i]]

    def _on_position(self, i, msg):
        self.positions[i] = msg

    def drone_pose(self, i):
        """(north, east, height, yaw) of drone i, measured from drone 1's start."""
        p = self.positions[i]
        if p is None or not p.xy_valid or not p.z_valid:
            return None
        yaw = p.heading if math.isfinite(p.heading) else 0.0
        return (p.x + self.spawn_north(i), p.y, -p.z, yaw)

    def now(self):
        return self.get_clock().now().nanoseconds / 1e9

    def camera_check(self):
        if self.done or self.spotter is None:
            return
        if not all(self.spotter.frames_seen):
            self.get_logger().info(
                f"Waiting for camera video ({self.spotter.camera_status()}). "
                "Is start_camera_bridge.sh running?")

    def land_all(self, ts, message):
        self.get_logger().info(message)
        for d in self.drones:
            d.command(ts, VehicleCommand.VEHICLE_CMD_NAV_LAND)
        self.done = True

    def in_background(self, fn, *args, **kwargs):
        """Gazebo commands take a moment; don't make the drones wait."""
        threading.Thread(target=fn, args=args, kwargs=kwargs,
                         daemon=True).start()

    def lock_on(self, ts):
        """Hiker spotted: fly the spotting drone over him and refine his spot."""
        log = self.get_logger().info
        if self.lock_start is None:
            drone, conf = self.spotter.spotted
            self.lock_start = self.now()
            self.chaser = drone - 1
            extra = (f" (the old math check said step {self.math_found_step})"
                     if self.math_found_step else "")
            log(f"HIKER SPOTTED BY CAMERA! Drone {drone} saw him at step "
                f"{self.env.steps}{extra}. Locking on...")
            est = self.spotter.best_estimate()
            if est:
                self.in_background(place_marker, est[1], est[0], log=log)

        est = self.spotter.best_estimate()
        if est is None:
            if self.now() - self.lock_start > 3.0:
                self.land_all(ts, "Couldn't work out where he is "
                                  "(no drone position yet). Landing.")
            return

        north, east, count = est
        if self.chaser_target is None:
            # Face the hiker from wherever the chaser is right now
            pose = self.drone_pose(self.chaser)
            if pose is not None:
                self.chaser_yaw = math.atan2(east - pose[1], north - pose[0])
        # A tilted camera can't see straight down, so park a bit back from
        # the hiker, facing him, so he sits in the middle of the picture.
        height = -ALTITUDES[self.chaser]
        back = height / math.tan(math.radians(self.tilt)) if self.tilt < 89 else 0.0
        self.chaser_target = self.world_to_local(
            self.chaser,
            north - back * math.cos(self.chaser_yaw),
            east - back * math.sin(self.chaser_yaw))

        if not self.marking and self.now() - self.lock_start > LOCK_SECONDS:
            true_n, true_e = self.hiker_spot
            err = math.hypot(north - true_n, east - true_e)
            log(f"LOCATED: hiker at {north:.1f} m north, {east:.1f} m east "
                f"(from {count} sightings). Real spot: {true_n:.1f} N, "
                f"{true_e:.1f} E -> off by {err:.1f} m.")
            self.in_background(place_marker, east, north, log=log)
            for i, d in enumerate(self.drones):
                if i != self.chaser:
                    d.command(ts, VehicleCommand.VEHICLE_CMD_NAV_LAND)
            log(f"Other drones landing. Drone {self.chaser + 1} stays above "
                "the hiker to guide rescuers. Press Ctrl+C to end.")
            self.marking = True

    def loop(self):
        ts = int(self.get_clock().now().nanoseconds / 1000)
        if self.done:
            return

        if self.marking:
            # Only the chaser keeps flying; it hovers over the hiker
            d = self.drones[self.chaser]
            d.heartbeat(ts)
            d.go_to(ts, self.chaser_target, self.chaser_yaw)
            self.lock_on(ts)
            return

        for i, d in enumerate(self.drones):
            d.heartbeat(ts)
            if self.lock_start and i == self.chaser and self.chaser_target:
                d.go_to(ts, self.chaser_target, self.chaser_yaw)
            else:
                d.go_to(ts, self.local_target(i, *self.env.pos[i]),
                        self.yaws[i])

        self.tick += 1
        if self.tick == RATE_HZ and not self.armed:
            for d in self.drones:
                d.command(ts, VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 6.0)
                d.command(ts, VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0)
            self.armed = True
            self.search_start = self.now() + TAKEOFF_SECONDS
            self.get_logger().info("Armed. Taking off...")
            return

        if not self.armed or self.now() < self.search_start:
            return

        # With vision on, YOLO is the only thing that can end the search
        if self.spotter is not None:
            self.spotter.active = True
            if self.spotter.spotted:
                self.lock_on(ts)      # stop searching, go mark the spot
                return

        if self.last_step_time and self.now() - self.last_step_time < STEP_SECONDS:
            return
        self.last_step_time = self.now()

        # One decision for the whole swarm
        if self.model is not None:
            action = ai_actions(self.model, self.env)
        else:
            action = self.mower.act()
        before = [self.cell_to_world(*p) for p in self.env.pos]
        _, done = self.env.step(action)
        steps = self.env.steps
        for i, p in enumerate(self.env.pos):
            n, e = self.cell_to_world(*p)
            dn, de = n - before[i][0], e - before[i][1]
            if dn or de:                       # turn to face the way we moved
                self.yaws[i] = math.atan2(de, dn)

        if self.spotter is not None and self.env.found:
            # Don't trust the math: remember when it would have said "found",
            # then keep searching until a camera actually sees him.
            if self.math_found_step is None:
                self.math_found_step = steps
            self.env.found = False
            done = steps >= self.env.max_steps

        if steps % 5 == 0:
            self.get_logger().info(
                f"Step {steps}: {100 * self.env.searched_fraction():.0f}% "
                f"of the likely area searched")

        if done:
            if self.env.found:
                self.land_all(ts, f"HIKER FOUND at step {steps}! Landing.")
            else:
                self.land_all(ts, "Time's up, hiker not found. Landing.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["ai", "lawnmower"], default="ai")
    ap.add_argument("--model", default="models/best_model.zip")
    ap.add_argument("--mission", type=int, default=None,
                    help="mission number to replay (same number = same hiker)")
    ap.add_argument("--hiker", type=float, nargs=2, metavar=("NORTH", "EAST"),
                    default=None,
                    help="hide the hiker yourself, in meters from drone 1's "
                         "start (north: -18 to 20, east: 0 to 38)")
    ap.add_argument("--vision", action="store_true",
                    help="use YOLO on the drone cameras to find the hiker "
                         "(needs start_camera_bridge.sh running)")
    ap.add_argument("--camera-tilt", type=float, default=45.0,
                    help="degrees the camera points below the horizon "
                         "(45 for x500_mono_cam_tilt, 90 for x500_mono_cam_down)")
    args = ap.parse_args()
    if args.mission is None:
        import random
        args.mission = random.randint(0, 9999)

    rclpy.init()
    node = AISearch(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
