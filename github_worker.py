import os
import requests
from supabase import create_client
from worker import get_transcription_data

# 1. Setup
job_id = os.environ["JOB_ID"]
video_url = os.environ["VIDEO_URL"]
supabase = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_KEY"])

file_path = f"{job_id}.mp4"

try:
    # 2. Download
    response = requests.get(video_url, stream=True)
    with open(file_path, "wb") as f:
        f.write(response.content)

    # 3. Process
    caption_data = get_transcription_data(file_path)

    # 4. Update Supabase
    supabase.table("jobs").update({
        "status": "completed",
        "result_url": caption_data
    }).eq("id", job_id).execute()

finally:
    if os.path.exists(file_path):
        os.remove(file_path)