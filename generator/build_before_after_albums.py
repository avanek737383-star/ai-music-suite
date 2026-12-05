import os
import subprocess
import soundfile as sf
import numpy as np
import scipy.signal as signal

INPUT_DIR = "/Users/avanek/Downloads/VX5600-Accolade"
REMASTER_OUT_DIR = os.path.join(INPUT_DIR, "Final_Remastered_Tracks")
os.makedirs(REMASTER_OUT_DIR, exist_ok=True)

TRACK_NAMES = [
    "Arabic Lounge",
    "Born to Dance",
    "Central Park",
    "Fugue",
    "Latin Party",
    "Kingston Sun",
    "Retro Beat",
    "Matchbox",
    "Bloom",
    "Duet",
    "I'm Fine",
    "Ukulele",
    "Voice of the Nature",
    "VZW Default Tone",
    "Bright",
    "Bubble Ring",
    "Melody Beep",
    "Simple Beep",
    "Telephone Ring"
]

SR = 44100

def master_analog_tape(audio, sr):
    if audio.ndim == 1:
        audio = np.column_stack([audio, audio])
        
    # 4-band crossovers
    sos_low = signal.butter(4, 160, btype='lowpass', fs=sr, output='sos')
    sos_body = signal.butter(4, [160, 800], btype='bandpass', fs=sr, output='sos')
    sos_mid = signal.butter(4, [800, 3500], btype='bandpass', fs=sr, output='sos')
    sos_high = signal.butter(4, 3500, btype='highpass', fs=sr, output='sos')

    low = signal.sosfilt(sos_low, audio, axis=0)
    body = signal.sosfilt(sos_body, audio, axis=0)
    mid = signal.sosfilt(sos_mid, audio, axis=0)
    high = signal.sosfilt(sos_high, audio, axis=0)

    # 1. LOW: Strict mono bass, zero vibrato/modulation (+14 dB)
    low_mono = low.mean(axis=1) * (10 ** (14.0 / 20.0))
    low_processed = np.column_stack([low_mono, low_mono])

    # 2. BODY: Warmth with tanh saturation (+8.5 dB)
    body_boosted = body * (10 ** (8.5 / 20.0))
    body_warm = np.tanh(body_boosted * 1.5) / 1.5

    # 3. MIDS & HIGHS: Tame harshness
    mid_tamed = mid * (10 ** (-9.0 / 20.0))
    high_tamed = high * (10 ** (-13.0 / 20.0))
    sos_air = signal.butter(2, 6800, btype='lowpass', fs=sr, output='sos')
    high_smooth = signal.sosfilt(sos_air, high_tamed, axis=0)

    # 4. STEREO WIDENING: Applied ONLY to upper bands (never low end)
    upper_bands = body_warm + mid_tamed + high_smooth
    mid_ch = upper_bands.mean(axis=1)
    side_ch = (upper_bands[:, 0] - upper_bands[:, 1]) * 1.2
    upper_bands[:, 0] = mid_ch + side_ch * 0.5
    upper_bands[:, 1] = mid_ch - side_ch * 0.5

    master = low_processed + upper_bands

    # 5. Analog Tape Soft-Saturation
    master = np.tanh(master * 1.2) / 1.2

    # 6. HARD-LOCK MONO BASS < 160Hz (Guarantees zero acoustic beating or stray vibrato)
    sos_sub_mono = signal.butter(4, 160, btype='lowpass', fs=sr, output='sos')
    final_sub = signal.sosfilt(sos_sub_mono, master, axis=0)
    final_sub_mono = final_sub.mean(axis=1)
    master = master - final_sub + np.column_stack([final_sub_mono, final_sub_mono])

    # 7. True Peak Normalization (-0.5 dB)
    peak = np.max(np.abs(master))
    if peak > 0:
        master = master / peak * 0.94
        
    return master

print("Step 1: Mastering all 19 tracks with Hard-Locked Mono Bass Analog Tape...")
processed_tracks = []

for idx, name in enumerate(TRACK_NAMES):
    in_mp3 = os.path.join(INPUT_DIR, f"{name}.mp3")
    if not os.path.exists(in_mp3):
        print(f"Warning: Missing {in_mp3}")
        continue
        
    tmp_wav = f"/tmp/track_{idx}_raw.wav"
    subprocess.run([
        "/opt/homebrew/bin/ffmpeg", "-y", "-i", in_mp3,
        "-ar", str(SR), tmp_wav
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    
    orig_audio, _ = sf.read(tmp_wav)
    if orig_audio.ndim == 1:
        orig_audio = np.column_stack([orig_audio, orig_audio])
        
    # Trim silence (< -48dB)
    mag = np.max(np.abs(orig_audio), axis=1)
    non_silent = np.where(mag > 0.004)[0]
    if len(non_silent) > 0:
        orig_audio = orig_audio[non_silent[0]:non_silent[-1]]
        
    # Master audio
    mastered_audio = master_analog_tape(orig_audio, SR)
    
    # Save individual remastered WAV & MP3
    out_master_wav = os.path.join(REMASTER_OUT_DIR, f"{idx+1:02d}_{name}.wav")
    sf.write(out_master_wav, mastered_audio, SR)
    
    processed_tracks.append((name, orig_audio, mastered_audio))
    print(f"  [{idx+1}/{len(TRACK_NAMES)}] Mastered {name}")

print(f"\nAll {len(processed_tracks)} tracks processed!")

# Step 2: Assemble Before & After Albums with identical 0.8s crossfades
print("\nStep 2: Assembling Before & After Albums...")
before_audio = []
after_audio = []
timestamps = []
current_samples = 0
CROSSFADE_SEC = 0.8
fade_len = int(CROSSFADE_SEC * SR)

for idx, (title, orig, mast) in enumerate(processed_tracks):
    # Equalize length of orig and mast
    min_len = min(len(orig), len(mast))
    orig = orig[:min_len]
    mast = mast[:min_len]
    
    # Record timestamp
    start_sec = int(current_samples / SR)
    mins = start_sec // 60
    secs = start_sec % 60
    timestamps.append(f"{mins:02d}:{secs:02d} - {title}")
    
    if len(before_audio) == 0:
        before_audio = orig
        after_audio = mast
        current_samples = min_len
    else:
        actual_fade = min(fade_len, len(before_audio), min_len)
        fade_out = np.linspace(1.0, 0.0, actual_fade)[:, np.newaxis]
        fade_in = np.linspace(0.0, 1.0, actual_fade)[:, np.newaxis]
        
        # Crossfade Before
        before_audio[-actual_fade:] = before_audio[-actual_fade:] * fade_out + orig[:actual_fade] * fade_in
        before_audio = np.vstack([before_audio, orig[actual_fade:]])
        
        # Crossfade After
        after_audio[-actual_fade:] = after_audio[-actual_fade:] * fade_out + mast[:actual_fade] * fade_in
        after_audio = np.vstack([after_audio, mast[actual_fade:]])
        
        current_samples = len(before_audio)

# Step 3: Write Output Albums
before_mp3 = os.path.join(INPUT_DIR, "VX5600_Accolade_BEFORE_Original_Album.mp3")
after_mp3 = os.path.join(INPUT_DIR, "VX5600_Accolade_AFTER_Remastered_Album.mp3")

before_flac = os.path.join(INPUT_DIR, "VX5600_Accolade_BEFORE_Original_Album.flac")
after_flac = os.path.join(INPUT_DIR, "VX5600_Accolade_AFTER_Remastered_Album.flac")

print("Writing Before & After FLACs and MP3s...")
sf.write(before_flac, before_audio, SR, format='FLAC', subtype='PCM_24')
sf.write(after_flac, after_audio, SR, format='FLAC', subtype='PCM_24')

subprocess.run(["/opt/homebrew/bin/ffmpeg", "-y", "-i", before_flac, "-b:a", "320k", before_mp3], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
subprocess.run(["/opt/homebrew/bin/ffmpeg", "-y", "-i", after_flac, "-b:a", "320k", after_mp3], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

# Step 4: Write Tracklist with Timestamps
tracklist_path = os.path.join(INPUT_DIR, "YOUTUBE_BEFORE_AFTER_TRACKLIST.txt")
with open(tracklist_path, "w") as f:
    f.write("LG VX5600 'Accolade' - Synchronized Before & After Tracklist\n")
    f.write("============================================================\n\n")
    f.write("TIMESTAMPS (Identical for both Before & After videos):\n")
    for t in timestamps:
        f.write(f"{t}\n")
    f.write(f"\nTotal Runtime: {int(current_samples/SR // 60)}m {int(current_samples/SR % 60)}s\n")

print(f"\nCOMPILATION COMPLETE! Total Runtime: {int(current_samples/SR // 60)}m {int(current_samples/SR % 60)}s")
for t in timestamps:
    print("  ", t)
