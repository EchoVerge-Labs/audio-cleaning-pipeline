# Source this before running stages that use onnxruntime-gpu (stage 9 DNSMOS):
#   source scripts/gpu_env.sh
# cuDNN/CUDA libs ship inside the Poetry venv (nvidia-* wheels) but aren't on
# the loader's search path, so onnxruntime can't find libcudnn and falls back to CPU.
_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
for _d in "$_root"/.venv/lib/python*/site-packages/nvidia/*/lib; do
  [ -d "$_d" ] && LD_LIBRARY_PATH="$_d${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
done
export LD_LIBRARY_PATH
unset _root _d
