#!/usr/bin/env python3
"""
Swarm takeoff: arms 3 simulated PX4 drones, flies them together in a
square pattern while keeping their formation, then lands them.

Run with the 3 drones and MicroXRCEAgent already running:
    python3 ~/ws_swarm/swarm_takeoff.py
"""
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from px4_msgs.msg import OffboardControlMode, TrajectorySetpoint, VehicleCommand

NUM_DRONES = 3          # drones started with -i 1, -i 2, -i 3
RATE_HZ = 10            # PX4 needs offboard messages at least 2x per second
ALTITUDE = -5.0         # meters; negative z means UP in PX4

# Waypoints (x = north, y = east, z = down), relative to each drone's own
# start point. Since every drone gets the same offsets, they keep their
# 2 m spacing and fly as a formation.
# (seconds after takeoff, [x, y, z])
MISSION = [
    (0,  [0.0,  0.0,  ALTITUDE]),
    (10, [10.0, 0.0,  ALTITUDE]),
    (20, [10.0, 10.0, ALTITUDE]),
    (30, [0.0,  10.0, ALTITUDE]),
    (40, [0.0,  0.0,  ALTITUDE]),
]
LAND_AFTER = 50         # seconds after takeoff


class Drone:
    """Publishers and helpers for one PX4 vehicle."""

    def __init__(self, node, instance, qos):
        self.node = node
        self.instance = instance
        self.sys_id = instance + 1   # PX4 sets MAV_SYS_ID = instance + 1
        ns = f"/uav_{instance}/fmu/in"
        self.mode_pub = node.create_publisher(
            OffboardControlMode, f"{ns}/offboard_control_mode", qos)
        self.setpoint_pub = node.create_publisher(
            TrajectorySetpoint, f"{ns}/trajectory_setpoint", qos)
        self.cmd_pub = node.create_publisher(
            VehicleCommand, f"{ns}/vehicle_command_v1", qos)

    def heartbeat(self, ts):
        msg = OffboardControlMode()
        msg.position = True
        msg.timestamp = ts
        self.mode_pub.publish(msg)

    def go_to(self, ts, pos):
        msg = TrajectorySetpoint()
        msg.position = [float(p) for p in pos]
        msg.yaw = 0.0
        msg.timestamp = ts
        self.setpoint_pub.publish(msg)

    def command(self, ts, cmd, p1=0.0, p2=0.0):
        msg = VehicleCommand()
        msg.command = cmd
        msg.param1 = float(p1)
        msg.param2 = float(p2)
        msg.target_system = self.sys_id
        msg.target_component = 1
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True
        msg.timestamp = ts
        self.cmd_pub.publish(msg)

    def start_offboard(self, ts):
        self.command(ts, VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 6.0)

    def arm(self, ts):
        self.command(ts, VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0)

    def land(self, ts):
        self.command(ts, VehicleCommand.VEHICLE_CMD_NAV_LAND)


class SwarmController(Node):
    def __init__(self):
        super().__init__("swarm_controller")
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.drones = [Drone(self, i, qos) for i in range(1, NUM_DRONES + 1)]
        self.tick = 0
        self.landed = False
        self.current_wp = -1
        self.create_timer(1.0 / RATE_HZ, self.loop)
        self.get_logger().info(f"Controlling {NUM_DRONES} drones...")

    def now_us(self):
        return int(self.get_clock().now().nanoseconds / 1000)

    def loop(self):
        ts = self.now_us()
        warmup = RATE_HZ  # stream setpoints for 1 s before switching modes

        if self.landed:
            return

        # Seconds since takeoff (negative during warm-up)
        t = (self.tick - warmup) / RATE_HZ

        if t >= LAND_AFTER:
            for d in self.drones:
                d.land(ts)
            self.get_logger().info("Landing all drones. Press Ctrl+C when they're down.")
            self.landed = True
            return

        # Pick the latest waypoint whose start time has passed
        wp_index = 0
        for i, (start, _) in enumerate(MISSION):
            if t >= start:
                wp_index = i
        target = MISSION[wp_index][1]
        if wp_index != self.current_wp and t >= 0:
            self.current_wp = wp_index
            self.get_logger().info(f"Waypoint {wp_index}: {target}")

        for d in self.drones:
            d.heartbeat(ts)
            d.go_to(ts, target)

        if self.tick == warmup:
            for d in self.drones:
                d.start_offboard(ts)
                d.arm(ts)
            self.get_logger().info("Offboard mode + arm sent. Taking off!")

        self.tick += 1


def main():
    rclpy.init()
    node = SwarmController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
