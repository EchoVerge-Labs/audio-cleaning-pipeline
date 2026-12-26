from src.worldspeech.config import load_config
from src.worldspeech.pipeline import run_pipeline

config = load_config()
# Limit to 1 record to make it fast
config["selection"]["max_records"] = 1

try:
    run_pipeline(config)
except Exception as e:
    import traceback
    traceback.print_exc()
