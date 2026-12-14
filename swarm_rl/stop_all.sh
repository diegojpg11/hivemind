#!/usr/bin/env bash
# Shut down everything that run_all.sh started.
tmux kill-session -t swarm 2>/dev/null
pkill -f px4_sitl_default/bin/px4 2>/dev/null
pkill -f "gz sim" 2>/dev/null
pkill -f MicroXRCEAgent 2>/dev/null
pkill -f parameter_bridge 2>/dev/null
echo "Everything stopped."
