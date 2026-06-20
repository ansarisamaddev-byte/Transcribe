import os
import sys
from faster_whisper import WhisperModel

# --- HARDWARE OPTIMIZATION SETUP ---
# "base" provides an optimal performance-to-accuracy balance for short-form video automation decks.
# Alternatives: "tiny" (faster but less accurate), "small", "medium", or "large-v3" (highly precise but resource-heavy).
MODEL_SIZE = "base"

# Defensive hardware routing configuration
# If your machine has an NVIDIA GPU with properly configured CUDA and cuDNN libraries,
# change device to "cuda" and compute_type to "float16" for a massive acceleration boost.
DEVICE_TYPE = "cpu" 
COMPUTE_TYPE = "int8"

print(f"[ASR Engine] Initializing context mapping matrix using Whisper size: '{MODEL_SIZE}'")
print(f"[ASR Engine] Target device allocation: [{DEVICE_TYPE.upper()}] with precision layer: [{COMPUTE_TYPE}]")

try:
    # Instantiate the model globally at startup so it stays persistent in system memory.
    # This prevents the API from dangerously re-loading the heavy model file on every single user upload.
    model = WhisperModel(MODEL_SIZE, device=DEVICE_TYPE, compute_type=COMPUTE_TYPE)
    print("[ASR Engine] Context loaded successfully. Listening for pipeline tasks...")
except Exception as init_error:
    print(f"[CRITICAL ENGINE FAULT] Failed to initialize Whisper model: {str(init_error)}")
    print("[CRITICAL ENGINE FAULT] Please verify your environment paths and package integrity.")
    sys.exit(1)


def generate_captions(video_path: str) -> list:
    """
    Ingests a raw media file container, extracts the primary audio bus stream,
    and runs local AI inference to calculate word-level vocal token boundaries.

    Args:
        video_path (str): The absolute filesystem path string pointing to the source video.

    Returns:
        list of dict: A synchronized timeline track array containing token metadata.
                      Format matches: {'text': str, 'start': float, 'end': float}
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Target video file descriptor could not be resolved: {video_path}")

    print(f"[ASR Inference] Beginning audio extraction track parsing for: {os.path.basename(video_path)}")
    
    # Execute transcription pipeline
    # CRITICAL PARAMETER: word_timestamps=True forces the engine to slice sentences down into atomic words.
    segments, info = model.transcribe(
        video_path, 
        word_timestamps=True,
        beam_size=5,
        vad_filter=True, # Voice Activity Detection filters out silent gaps to minimize model hallucinations
        vad_parameters=dict(min_silence_duration_ms=500)
    )

    print(f"[ASR Inference] Detected speech language profile: '{info.language}' with a confidence value of: {info.language_probability:.2f}")

    raw_word_timestamps = []

    # Iterate through structural sentence block segments
    for segment in segments:
        # Verify that the word-level token array was successfully populated
        if segment.words:
            for word in segment.words:
                # Append individual text data vectors matching the layout expected by api.py
                raw_word_timestamps.append({
                    "text": word.word,     # The single word string (includes punctuation if appended)
                    "start": round(word.start, 3), # Temporal start position normalized to 3 decimal places
                    "end": round(word.end, 3)      # Temporal end position normalized to 3 decimal places
                })

    print(f"[ASR Inference] Successfully extracted {len(raw_word_timestamps)} word-level timeline tokens.")
    return raw_word_timestamps


if __name__ == "__main__":
    # Isolated unit testing entry point for evaluating network extraction and ASR inference
    print("--- Running Isolated Transcriber Component Test Loop ---")
    
    test_url = "https://res.cloudinary.com/dusdbgfey/video/upload/v1781835826/caption-editor-uploads/chgmgdqijjngdk9qrrhw.mp4"
    
    try:
        print(f"[Network Operations] Initiating secure payload retrieval from remote URI: {test_url}")
        
        # Provision an ephemeral local storage buffer to stage the media container
        with tempfile.NamedTemporaryFile(delete=True, suffix=".mp4") as temp_media_buffer:
            urllib.request.urlretrieve(test_url, temp_media_buffer.name)
            print(f"[Network Operations] Asset successfully buffered to local ephemeral storage: {temp_media_buffer.name}")
            
            # Execute inference pipeline on the localized asset
            results = generate_captions(temp_media_buffer.name)
            
            print("\n[Inference Output] Initial 5 extracted chronological tokens:")
            for token in results[:5]:
                print(f"  {token['start']:.2f}s -> {token['end']:.2f}s | Token: {token['text']}")
                
    except urllib.error.URLError as net_err:
        print(f"[CRITICAL NETWORK FAULT] Failed to resolve remote URI: {str(net_err)}")
    except Exception as test_err:
        print(f"[CRITICAL EXECUTION FAILURE] Component testing aborted: {str(test_err)}")