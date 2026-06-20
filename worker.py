import transcriber
import numpy as np

def chunk_timestamps(timestamps: list, max_words: int = 5, max_gap: float = 0.4) -> list:
    """Groups incoming continuous ASR lexical text streams into structured subtitle blocks."""
    chunks = []
    current_chunk = []
    
    for packet in timestamps:
        break_chunk = False
        if len(current_chunk) >= max_words:
            break_chunk = True
        elif current_chunk:
            gap = packet['start'] - current_chunk[-1]['end']
            if gap > max_gap:
                break_chunk = True
            elif any(char in current_chunk[-1]['text'] for char in ['.', '!', '?']):
                break_chunk = True
                
        if break_chunk and current_chunk:
            chunks.append({
                'words': current_chunk,
                'start': current_chunk[0]['start'],
                'end': current_chunk[-1]['end']
            })
            current_chunk = []
        current_chunk.append(packet)
        
    if current_chunk:
        chunks.append({
            'words': current_chunk,
            'start': current_chunk[0]['start'],
            'end': current_chunk[-1]['end']
        })
    return chunks

def get_transcription_data(input_path: str):
    """
    Pure transcription logic.
    """
    # 1. Generate text timelines
    raw_word_timestamps = transcriber.generate_captions(input_path)
    # 2. Package into chunks
    return chunk_timestamps(raw_word_timestamps, max_words=5)


if __name__ == "__main__":
    heavy_transcription_and_render_worker("6a6d5601ff62478ea48037623a751a29", "https://res.cloudinary.com/dusdbgfey/video/upload/v1781406847/automated_outputs/lrfnqcxq0gj4wsdr4rtu.mp4.mp4")