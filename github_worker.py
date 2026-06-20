import os
import json
import requests
from supabase import create_client
from worker import get_transcription_data

# GitHub Actions passes event data through a local JSON file path
EVENT_PATH = os.environ.get("GITHUB_EVENT_PATH")
if not EVENT_PATH:
    raise FileNotFoundError("GITHUB_EVENT_PATH environment variable is missing.")

with open(EVENT_PATH, "r") as f:
    event = json.load(f)

# Extract straight from your lean payload keys
job_id = event['client_payload']['jobId']
video_url = event['client_payload']['videoUrl']

# Initialize Supabase client
supabase = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_KEY"])
file_path = f"{job_id}.mp4"

try:
    print(f"[Worker] Starting Job {job_id}. Marking status as processing...")
    supabase.table("jobs").update({"status": "processing"}).eq("id", job_id).execute()

    print(f"[Worker] Downloading streaming asset from: {video_url}")
    response = requests.get(video_url, stream=True, timeout=30)
    response.raise_for_status()
    
    with open(file_path, "wb") as f:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)

    print(f"[Worker] Download complete. Commencing Whisper ASR Inference...")
    caption_data = get_transcription_data(file_path)

    print(f"[Worker] Processing complete. Writing captions payload directly back to Supabase...")
    supabase.table("jobs").update({
        "status": "completed",
        "result_url": caption_data
    }).eq("id", job_id).execute()
    
    print(f"[Worker] Successfully closed task lifecycle for Job {job_id}")

except Exception as e:
    print(f"[Worker System Fault]: {e}")
    try:
        supabase.table("jobs").update({
            "status": "failed",
            "error_message": str(e)
        }).eq("id", job_id).execute()
    except Exception as db_err:
        print(f"Failed to record fault block to Supabase instance: {db_err}")
        
finally:
    if os.path.exists(file_path):
        os.remove(file_path)