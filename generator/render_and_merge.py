import os
import glob
import subprocess
import soundfile as sf
import numpy as np

SOUNDFONT = "/Users/avanek/ai-music-generator/soundfonts/FluidR3_GM.sf2"
OUTPUT_DIR = "/Users/avanek/Downloads/VX5600-Accolade/Modern_Studio_WAVs"
ALBUM_DIR = "/Users/avanek/Downloads/VX5600-Accolade"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Collect all tracks in organized playlist order
main_names = [
    ("Arabic Lounge", "/Users/avanek/Downloads/VX5600-Accolade/Extracted_MIDIs/Arabic Lounge_basic_pitch.mid"),
    ("Born to Dance", "/Users/avanek/Downloads/VX5600-Accolade/Extracted_MIDIs/Born to Dance_basic_pitch.mid"),
    ("Central Park", "/Users/avanek/Downloads/VX5600-Accolade/Extracted_MIDIs/Central Park_basic_pitch.mid"),
    ("Fugue (Cathedral Organ)", "/tmp/Fugue_organ.mid"),
    ("Latin Party", "/Users/avanek/Downloads/VX5600-Accolade/Extracted_MIDIs/Latin Party_basic_pitch.mid"),
    ("Kingston Sun", "/Users/avanek/Downloads/VX5600-Accolade/Extracted_MIDIs/Kingston Sun_basic_pitch.mid"),
    ("Retro Beat", "/Users/avanek/Downloads/VX5600-Accolade/Extracted_MIDIs/Retro Beat_basic_pitch.mid"),
    ("Matchbox", "/Users/avanek/Downloads/VX5600-Accolade/Extracted_MIDIs/Matchbox_basic_pitch.mid"),
    ("Bloom", "/Users/avanek/Downloads/VX5600-Accolade/Extracted_MIDIs/Bloom_basic_pitch.mid"),
    ("Duet", "/Users/avanek/Downloads/VX5600-Accolade/Extracted_MIDIs/Duet_basic_pitch.mid"),
    ("I'm Fine", "/Users/avanek/Downloads/VX5600-Accolade/Extracted_MIDIs/I'm Fine_basic_pitch.mid"),
    ("Ukulele", "/Users/avanek/Downloads/VX5600-Accolade/Extracted_MIDIs/Ukulele_basic_pitch.mid"),
    ("Voice of the Nature", "/Users/avanek/Downloads/VX5600-Accolade/Extracted_MIDIs/Voice of the Nature_basic_pitch.mid"),
    ("VZW Default Tone", "/Users/avanek/Downloads/VX5600-Accolade/Extracted_MIDIs/VZW Default Tone_basic_pitch.mid"),
    ("Beethovens Fifth", "/Users/avanek/Downloads/VX5600-Accolade/Downloadable/Beethovens_fifth.mid"),
    ("Dreamsequence", "/Users/avanek/Downloads/VX5600-Accolade/Downloadable/Dreamsequence.mid"),
    ("Ode To Joy", "/Users/avanek/Downloads/VX5600-Accolade/Downloadable/Ode_to_joy.mid"),
    ("Rainforest", "/Users/avanek/Downloads/VX5600-Accolade/Downloadable/Rainforest.mid"),
    ("Train", "/Users/avanek/Downloads/VX5600-Accolade/Downloadable/Train.mid"),
    ("Door Bell", "/Users/avanek/Downloads/VX5600-Accolade/Door Bell.mid")
]

tracks_to_process = [(name, path) for name, path in main_names if os.path.exists(path)]

rendered_wavs = []
sr = 44100

for idx, (title, midi_path) in enumerate(tracks_to_process):
    raw_wav = os.path.join(OUTPUT_DIR, f"{idx+1:02d}_{title}_raw.wav")
    final_wav = os.path.join(OUTPUT_DIR, f"{idx+1:02d}_{title}.wav")
    
    # 1. Render with FluidR3
    cmd_synth = [
        "/opt/homebrew/bin/fluidsynth",
        "-ni", "-r", "44100",
        "-F", raw_wav,
        SOUNDFONT,
        midi_path
    ]
    subprocess.run(cmd_synth, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    
    # 2. Master with FFmpeg at strict 44.1kHz
    cmd_master = [
        "/opt/homebrew/bin/ffmpeg", "-y", "-i", raw_wav,
        "-ar", "44100",
        "-af", "aecho=0.88:0.75:25|38:0.25|0.15,bass=g=5:f=110:w=0.6,loudnorm=I=-14:TP=-1.0:LRA=10",
        final_wav
    ]
    subprocess.run(cmd_master, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    
    if os.path.exists(raw_wav):
        os.remove(raw_wav)
        
    rendered_wavs.append((title, final_wav))

print(f"Rendered {len(rendered_wavs)} tracks at strict 44.1kHz.")

combined_audio = []
timestamps = []
current_samples = 0
CROSSFADE_SEC = 0.8
crossfade_samples = int(CROSSFADE_SEC * sr)

for idx, (title, wav_path) in enumerate(rendered_wavs):
    data, track_sr = sf.read(wav_path)
    if track_sr != sr:
        raise ValueError(f"Unexpected sample rate {track_sr} on {title}")
    if data.ndim == 1:
        data = np.column_stack([data, data])
        
    # Trim silence at start and end
    mag = np.max(np.abs(data), axis=1)
    thresh = 0.003
    non_silent = np.where(mag > thresh)[0]
    if len(non_silent) > 0:
        data = data[non_silent[0]:non_silent[-1]]
        
    start_sec = int(current_samples / sr)
    mins = start_sec // 60
    secs = start_sec % 60
    ts_str = f"{mins:02d}:{secs:02d}"
    timestamps.append(f"{ts_str} - {title}")
    
    if len(combined_audio) == 0:
        combined_audio = data
        current_samples = len(data)
    else:
        fade_len = min(crossfade_samples, len(combined_audio), len(data))
        fade_out = np.linspace(1.0, 0.0, fade_len)[:, np.newaxis]
        fade_in = np.linspace(0.0, 1.0, fade_len)[:, np.newaxis]
        
        combined_audio[-fade_len:] = combined_audio[-fade_len:] * fade_out + data[:fade_len] * fade_in
        combined_audio = np.vstack([combined_audio, data[fade_len:]])
        current_samples = len(combined_audio)

album_flac = os.path.join(ALBUM_DIR, "VX5600_Accolade_Remastered_Album.flac")
album_mp3 = os.path.join(ALBUM_DIR, "VX5600_Accolade_Remastered_Album.mp3")

sf.write(album_flac, combined_audio, sr, format='FLAC', subtype='PCM_24')

subprocess.run([
    "/opt/homebrew/bin/ffmpeg", "-y", "-i", album_flac,
    "-b:a", "320k", album_mp3
], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

tracklist_file = os.path.join(ALBUM_DIR, "YOUTUBE_TRACKLIST.txt")
with open(tracklist_file, "w") as f:
    f.write("LG VX5600 'Accolade' - Fully Remastered Studio Soundtrack (44.1kHz)\n")
    f.write("===================================================================\n\n")
    f.write("TIMESTAMPS / TRACKLIST:\n")
    for t in timestamps:
        f.write(f"{t}\n")
    f.write("\nRendered with 24-bit Studio Instruments & FluidR3 SoundFont\n")

print(f"Compilation Complete! Total runtime: {int(current_samples/sr // 60)}m {int(current_samples/sr % 60)}s")
for t in timestamps:
    print("  ", t)
