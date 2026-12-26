from src.stage5_speech_music.segmenter_backend import InaSpeechMusicBackend
import warnings

# Suppress warnings to make output cleaner
warnings.filterwarnings('ignore')

try:
    print("Initializing backend...")
    backend = InaSpeechMusicBackend(vad_engine='smn', detect_gender=False)
    print("Backend initialized.")
except Exception as e:
    import traceback
    traceback.print_exc()
