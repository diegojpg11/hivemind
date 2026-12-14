"""
Put things into the running Gazebo world: the hidden hiker, and markers.

Uses Gazebo's command line tool (`gz service`), so nothing extra needs
installing. Gazebo uses East-North-Up coordinates: x = east, y = north.
"""
import re
import subprocess

# Person models from Gazebo's online model library (Fuel). If none of them
# can be downloaded, a simple orange "person-sized" stand-in is used instead.
PERSON_MODELS = [
    "https://fuel.gazebosim.org/1.0/OpenRobotics/models/Rescue Randy",
    "https://fuel.gazebosim.org/1.0/OpenRobotics/models/Casual female",
]

STAND_IN_SDF = """<?xml version="1.0"?>
<sdf version="1.9">
  <model name="hiker">
    <static>true</static>
    <link name="body">
      <pose>0 0 0.9 0 0 0</pose>
      <visual name="v">
        <geometry><cylinder><radius>0.25</radius><length>1.8</length></cylinder></geometry>
        <material><ambient>1 0.4 0 1</ambient><diffuse>1 0.4 0 1</diffuse></material>
      </visual>
      <collision name="c">
        <geometry><cylinder><radius>0.25</radius><length>1.8</length></cylinder></geometry>
      </collision>
    </link>
  </model>
</sdf>"""


MARKER_SDF = """<?xml version="1.0"?>
<sdf version="1.9">
  <model name="rescue_marker">
    <static>true</static>
    <link name="pole">
      <pose>0 0 1.5 0 0 0</pose>
      <visual name="pole">
        <geometry><cylinder><radius>0.08</radius><length>3</length></cylinder></geometry>
        <material><ambient>1 0 0 1</ambient><diffuse>1 0 0 1</diffuse>
          <emissive>0.6 0 0 1</emissive></material>
      </visual>
      <visual name="flag">
        <pose>0.4 0 1.2 0 0 0</pose>
        <geometry><box><size>0.8 0.05 0.5</size></box></geometry>
        <material><ambient>1 0 0 1</ambient><diffuse>1 0 0 1</diffuse>
          <emissive>0.6 0 0 1</emissive></material>
      </visual>
    </link>
  </model>
</sdf>"""


def _gz(service, reqtype, reptype, req, timeout_ms=10000):
    cmd = ["gz", "service", "-s", service, "--reqtype", reqtype,
           "--reptype", reptype, "--timeout", str(timeout_ms), "--req", req]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True,
                             timeout=timeout_ms / 1000 + 5)
        return "data: true" in out.stdout
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def world_name():
    """Find the name of the running Gazebo world (PX4's is usually 'default')."""
    try:
        out = subprocess.run(["gz", "service", "-l"], capture_output=True,
                             text=True, timeout=10).stdout
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    m = re.search(r"/world/([^/\s]+)/create\b", out)
    return m.group(1) if m else None


def remove_model(world, name):
    _gz(f"/world/{world}/remove", "gz.msgs.Entity", "gz.msgs.Boolean",
        f'name: "{name}" type: MODEL')


def spawn_hiker(east, north, log=print):
    """Place a person at (east, north) meters from drone 1's start point."""
    world = world_name()
    if world is None:
        log("Couldn't reach Gazebo, so the hiker won't be visible "
            "(the search still works).")
        return False
    remove_model(world, "hiker")   # clear the last mission's hiker
    pose = f"pose: {{position: {{x: {east}, y: {north}, z: 0}}}}"
    for url in PERSON_MODELS:
        req = f'sdf_filename: "{url}", name: "hiker", {pose}'
        if _gz(f"/world/{world}/create", "gz.msgs.EntityFactory",
               "gz.msgs.Boolean", req, timeout_ms=30000):
            log(f"Hiker placed in Gazebo ({url.rsplit('/', 1)[-1]}).")
            return True
    ok = _spawn_sdf(world, STAND_IN_SDF, "hiker", pose)
    log("Hiker placed in Gazebo (orange stand-in)." if ok else
        "Couldn't place the hiker in Gazebo.")
    return ok


def _spawn_sdf(world, sdf, name, pose):
    sdf = sdf.replace('"', '\\"').replace("\n", " ")
    req = f'sdf: "{sdf}", name: "{name}", {pose}'
    return _gz(f"/world/{world}/create", "gz.msgs.EntityFactory",
               "gz.msgs.Boolean", req)


def clear_marker():
    world = world_name()
    if world:
        remove_model(world, "rescue_marker")


def place_marker(east, north, log=print):
    """Plant a red flag where the swarm thinks the hiker is."""
    world = world_name()
    if world is None:
        return False
    remove_model(world, "rescue_marker")
    pose = f"pose: {{position: {{x: {east:.2f}, y: {north:.2f}, z: 0}}}}"
    ok = _spawn_sdf(world, MARKER_SDF, "rescue_marker", pose)
    if ok:
        log("Red flag planted where the swarm thinks the hiker is.")
    return ok
