import os
import subprocess
import time

VIDEO_DIR = "/Users/avanek/Downloads/VX5600-Accolade"

def render_video(is_remastered):
    if is_remastered:
        concat_txt = "/tmp/concat_after.txt"
        audio_file = os.path.join(VIDEO_DIR, "VX5600_Accolade_AFTER_Remastered_Album.mp3")
        filter_file = "/tmp/filters_after.txt"
        out_video = os.path.join(VIDEO_DIR, "VX5600_Accolade_AFTER_Remastered_Video.mp4")
        name = "AFTER (Remastered 2026)"
    else:
        concat_txt = "/tmp/concat_before.txt"
        audio_file = os.path.join(VIDEO_DIR, "VX5600_Accolade_BEFORE_Original_Album.mp3")
        filter_file = "/tmp/filters_before.txt"
        out_video = os.path.join(VIDEO_DIR, "VX5600_Accolade_BEFORE_Original_Video.mp4")
        name = "BEFORE (Original 2009)"
        
    with open(filter_file) as f:
        vf_string = f.read()

    print(f"=== Rendering {name} Album Video ===")
    print(f"Output: {out_video}")
    t0 = time.time()
    
    cmd = [
        "/opt/homebrew/bin/ffmpeg", "-y",
        "-f", "concat", "-safe", "0", "-i", concat_txt,
        "-i", audio_file,
        "-vf", vf_string,
        "-map", "0:v", "-map", "1:a",
        "-c:v", "h264_videotoolbox", "-b:v", "4500k",
        "-c:a", "aac", "-b:a", "320k",
        out_video
    ]
    
    res = subprocess.run(cmd)
    elapsed = time.time() - t0
    print(f"Finished {name} in {elapsed:.1f}s with returncode {res.returncode}")
    return res.returncode == 0

if __name__ == "__main__":
    # Render AFTER first
    success_after = render_video(True)
    if success_after:
        after_path = os.path.join(VIDEO_DIR, "VX5600_Accolade_AFTER_Remastered_Video.mp4")
        print(f"Opening Remastered Video: {after_path}")
        subprocess.run(["open", after_path])
        
    # Render BEFORE second
    success_before = render_video(False)
    print("All renders complete!")
