#!/usr/bin/env bash
# Start EVERYTHING with one command: 3 drones, bridges, viewer, and the search.
#
#   bash run_all.sh                     # AI search with YOLO eyes
#   bash run_all.sh --hiker -16 36      # hide the hiker yourself
#   bash run_all.sh --policy lawnmower  # fly the old sweep instead
#   bash stop_all.sh                    # shut it all down
#
# Everything runs in tabs inside one terminal (tmux):
#   click a tab name at the bottom, or Ctrl+B, let go, then a number (0-6)
#   Ctrl+B then d               hide it all (it keeps running);
#                               come back with:  tmux attach -t swarm

SESSION=swarm
PX4_DIR="$HOME/PX4-Autopilot"
RL_DIR="$HOME/swarm_rl"
# Which drone: x500_mono_cam_tilt (camera 45 deg down, default) or
# x500_mono_cam_down (straight down):  DRONE_MODEL=x500_mono_cam_down bash run_all.sh
DRONE_MODEL=${DRONE_MODEL:-x500_mono_cam_tilt}
MODEL=gz_$DRONE_MODEL
TILT=45
[ "$DRONE_MODEL" = x500_mono_cam_down ] && TILT=90
SEARCH_ARGS="--vision --camera-tilt $TILT $*"

# Put our tilted-camera drone where PX4 looks for drone models (one time)
PX4_MODELS="$PX4_DIR/Tools/simulation/gz/models"
if [ -d "$RL_DIR/px4_models/$DRONE_MODEL" ]; then
  mkdir -p "$PX4_MODELS/$DRONE_MODEL"
  cp -r "$RL_DIR/px4_models/$DRONE_MODEL/." "$PX4_MODELS/$DRONE_MODEL/"
fi
if [ ! -d "$PX4_MODELS/$DRONE_MODEL" ]; then
  echo "ERROR: drone model $DRONE_MODEL not found in $PX4_MODELS"
  exit 1
fi

if ! command -v tmux >/dev/null; then
  echo "Installing tmux (one time)..."
  sudo apt install -y tmux || exit 1
fi

# Windows opened by tmux don't read ~/.bashrc, so load ROS 2 and the GPU fix
# here. ROS's camera bridge package ships its own partial `gz` tool (no
# `gz sim`), so we put the full Gazebo install back in front of it.
SETUP="source /opt/ros/jazzy/setup.bash; \
source $HOME/ws_swarm/install/setup.bash; \
export GALLIUM_DRIVER=d3d12; \
export PATH=/usr/bin:\$PATH; \
export GZ_CONFIG_PATH=/usr/share/gz:\$GZ_CONFIG_PATH"

if ! (eval "$SETUP"; gz sim --help >/dev/null 2>&1); then
  echo "ERROR: 'gz sim' isn't available. Is Gazebo installed? (run PX4's ubuntu.sh)"
  exit 1
fi

drone() {  # drone <number> <north offset>
  local extra="PX4_GZ_STANDALONE=1"
  [ "$1" = 1 ] && extra="HEADLESS=1"
  echo "$SETUP; cd $PX4_DIR && $extra PX4_SYS_AUTOSTART=4001 \
PX4_GZ_MODEL_POSE='0,$2' PX4_SIM_MODEL=$MODEL \
./build/px4_sitl_default/bin/px4 -i $1; exec bash"
}

tmux kill-session -t "$SESSION" 2>/dev/null

echo "Starting drone 1 (and the simulation)..."
tmux new-session -d -s "$SESSION" -n drone1 "$(drone 1 0)"
tmux set -t "$SESSION" mouse on   # click the tabs at the bottom
sleep 12
echo "Starting drones 2 and 3..."
tmux new-window -t "$SESSION" -n drone2 "$(drone 2 2)"
sleep 4
tmux new-window -t "$SESSION" -n drone3 "$(drone 3 4)"
sleep 4
echo "Starting bridges and viewer..."
tmux new-window -t "$SESSION" -n agent "$SETUP; MicroXRCEAgent udp4 -p 8888; exec bash"
tmux new-window -t "$SESSION" -n cameras "$SETUP; cd $RL_DIR && DRONE_MODEL=$DRONE_MODEL bash start_camera_bridge.sh; exec bash"
tmux new-window -t "$SESSION" -n viewer "$SETUP; gz sim -g; exec bash"
echo "Starting the search (gives the drones 25 s to get ready)..."
tmux new-window -t "$SESSION" -n search "$SETUP; cd $RL_DIR && \
echo 'Waiting 25 s for the drones to get ready...' && sleep 25 && \
python3 swarm_ai_search.py $SEARCH_ARGS; exec bash"

tmux attach -t "$SESSION"
