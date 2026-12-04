#!/bin/bash
# One-time setup on the Zaratan cluster (UMD). Run on a login node from the repository root:
#   bash setup_zaratan.sh
# Creates .venv with Python 3.10 (via uv, no module needed) and checks headless MuJoCo rendering.
set -e
cd "$(dirname "$0")"

command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

# Where the environment lives. Default: home (~10 GB quota; the env needs ~6 GB).
# Set ENV_DIR to a scratch path to put it there instead.
ENV_DIR=${ENV_DIR:-$HOME/aloha_env}
export UV_CACHE_DIR=$ENV_DIR/uv-cache          # same filesystem as the venv, so uv hardlinks instead of copying
export UV_PYTHON_INSTALL_DIR=$ENV_DIR/uv-python
mkdir -p "$ENV_DIR"
uv venv --python 3.10 "$ENV_DIR/venv"
ln -sfn "$ENV_DIR/venv" .venv
source .venv/bin/activate
# Linux torch wheels from PyPI include CUDA support
uv pip install -r requirements.txt   # pinned versions we used
uv pip install -e act/detr

python -c "import mujoco, dm_control, torch; print('mujoco', mujoco.__version__, '| torch', torch.__version__)"

# The cluster has no display, so MuJoCo must render off-screen: EGL (GPU nodes, or Mesa) or OSMesa (CPU only).
for backend in egl osmesa; do
    if MUJOCO_GL=$backend python -c "
from dm_control import mujoco
p = mujoco.Physics.from_xml_path('act/assets/bimanual_viperx_handover_place.xml')
img = p.render(height=480, width=640, camera_id='top')
assert img.mean() > 0
" 2>/dev/null; then
        echo "Off-screen rendering works with MUJOCO_GL=$backend"
    else
        echo "Off-screen rendering does NOT work with MUJOCO_GL=$backend on this node"
    fi
done
