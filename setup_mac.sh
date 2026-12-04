#!/bin/bash
# One-time setup on macOS (Apple Silicon). Run from the repository root: bash setup_mac.sh
set -e
cd "$(dirname "$0")"

if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh   # installs uv to ~/.local/bin
    export PATH="$HOME/.local/bin:$PATH"
fi
uv venv --python 3.10 .venv
source .venv/bin/activate
uv pip install -r requirements.txt   # pinned versions we used
uv pip install -e act/detr

# mujoco 2.3.7 looks for OpenGL at an old macOS path; point it at the real framework
sed -i '' "s#'/System/Library/OpenGL.framework/OpenGL'#'/System/Library/Frameworks/OpenGL.framework/OpenGL'#" \
    .venv/lib/python3.10/site-packages/mujoco/cgl/cgl.py

python -c "import mujoco, dm_control, torch; print('mujoco', mujoco.__version__, '| torch', torch.__version__, '| mps', torch.backends.mps.is_available())"
