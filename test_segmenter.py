from src.stage5_speech_music.segmenter_backend import InaSpeechMusicBackend
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')

try:
    print("Initializing backend...")
    backend = InaSpeechMusicBackend(vad_engine='smn', detect_gender=False)
    print("Backend initialized. Getting segment...")
    
    # Get a sample audio file from cache or somewhere
    # I'll just find one first using glob
    import glob
    audio_files = glob.glob('data/worldspeech/cache/*/*/*.audio') + glob.glob('data/worldspeech/cache/*/*/*.wav')
    if audio_files:
        test_file = audio_files[0]
        print(f"Testing on {test_file}")
        spans = backend.segment(Path(test_file))
        print("Success! Spans:", spans)
    else:
        print("No audio files found for testing.")
except Exception as e:
    import traceback
    traceback.print_exc()
