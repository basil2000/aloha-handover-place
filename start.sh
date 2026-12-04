#!/bin/bash
# One command to try the project:
#   ./start.sh
# The first run sets up the Python environment in .venv (a few minutes). Then a menu lets you pick the scripted
# teacher or one of our trained models; the model is downloaded, the robot runs in a 3D window, and the log,
# results and videos are saved in outputs/.
# Works on macOS (Apple Silicon) and Linux. On Windows, run it inside WSL2 (Ubuntu).
# Options without the menu: ./start.sh --help
set -e
cd "$(dirname "$0")"

if [ ! -f .venv/.setup_done ]; then
    echo "First run: setting up the Python environment in .venv (a few minutes; downloads PyTorch and MuJoCo)."
    case "$(uname -s)" in
        Darwin) bash setup_mac.sh ;;
        Linux)  ENV_DIR="$PWD/.env_linux" bash setup_zaratan.sh ;;
        *)      echo "Unsupported system: use macOS or Linux (on Windows: WSL2)."; exit 1 ;;
    esac
    touch .venv/.setup_done
    echo
fi

cd act
if [ "$(uname -s)" = Linux ] && [ -z "$DISPLAY" ] && [ -z "$WAYLAND_DISPLAY" ]; then
    export MUJOCO_GL=${MUJOCO_GL:-egl}       # no screen: render off-screen (use with --no_window)
fi
if [ "$(uname -s)" = Darwin ]; then
    exec ../.venv/bin/mjpython play.py "$@"    # macOS needs mjpython for the 3D window
else
    exec ../.venv/bin/python play.py "$@"
fi
