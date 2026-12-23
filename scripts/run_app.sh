#!/usr/bin/env bash
# Launch the Streamlit app with the GPU libraries on the loader path.
cd "$(dirname "$0")/.." || exit 1
export PATH="$HOME/.local/bin:$PATH"
source scripts/gpu_env.sh
exec poetry run streamlit run app/streamlit_app.py --server.headless true "$@"
