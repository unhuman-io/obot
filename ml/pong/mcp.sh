#!/bin/bash
# The rig as tools for an AI assistant (mcp.py), on stdin and stdout:  claude mcp add pong -- ssh root@RIG pong/mcp.sh
cd "$(dirname "$(readlink -f "$0")")" || exit 1
. ./rig.sh
export PYTHONPATH="$PWD/python:$PWD/site"
exec $PYTHON mcp.py
