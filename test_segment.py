import json, sys
with open('data/runs/7190582f/logs/stage5_dropped.jsonl') as f:
    sample = json.loads(f.readline())['local_path']
print("Testing:", sample)
try:
    import os
    os.environ.setdefault('TF_USE_LEGACY_KERAS', '1')
    import numpy as _np
    if not hasattr(_np.lib, 'pad'):
        _np.lib.pad = _np.pad
    from inaSpeechSegmenter import Segmenter
    seg = Segmenter(vad_engine='smn', detect_gender=False)
    result = seg(sample)
    print("SUCCESS:", result[:3])
except Exception as e:
    import traceback
    traceback.print_exc()
