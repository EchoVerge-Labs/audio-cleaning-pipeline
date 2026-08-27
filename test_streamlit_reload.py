import os
import sys
import json
import importlib

# 1. Simulate the FIRST RUN (unpatched)
# Remove our patch from segmenter_backend.py temporarily to simulate the first run
original_code = open('src/stage5_speech_music/segmenter_backend.py').read()
unpatched_code = original_code.replace('if not hasattr(_np.lib, "pad"):', '#if not hasattr(_np.lib, "pad"):')
unpatched_code = unpatched_code.replace('_np.lib.pad = _np.pad', '#_np.lib.pad = _np.pad')
with open('src/stage5_speech_music/segmenter_backend.py', 'w') as f:
    f.write(unpatched_code)

import src.stage5_speech_music.speech_music as sm
from src.stage5_speech_music.segmenter_backend import InaSpeechMusicBackend

with open('data/runs/7190582f/logs/stage5_dropped.jsonl') as f:
    sample = json.loads(f.readline())['local_path']

print("--- First Run ---")
backend = InaSpeechMusicBackend(vad_engine='smn', detect_gender=False)
try:
    backend.segment(sample)
    print("SUCCESS on first run!?")
except Exception as e:
    print("Failed on first run, as expected:", repr(e))

# 2. Simulate STREAMLIT HOT RELOAD
print("--- Simulating Hot Reload ---")
# Restore the patched code
with open('src/stage5_speech_music/segmenter_backend.py', 'w') as f:
    f.write(original_code)

importlib.reload(sys.modules['src.stage5_speech_music.segmenter_backend'])
importlib.reload(sys.modules['src.stage5_speech_music.speech_music'])

from src.stage5_speech_music.segmenter_backend import InaSpeechMusicBackend
backend2 = InaSpeechMusicBackend(vad_engine='smn', detect_gender=False)
try:
    res = backend2.segment(sample)
    print("SUCCESS on second run:", res[:3])
except Exception as e:
    print("Failed on second run:", type(e).__name__, str(e))
