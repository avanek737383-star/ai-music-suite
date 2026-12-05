import os
import re
import subprocess
import soundfile as sf
import numpy as np
from PIL import Image, ImageDraw, ImageFont

VIDEO_DIR = "/Users/avanek/Downloads/VX5600-Accolade"
SLIDES_BEFORE_DIR = "/tmp/slides_before"
SLIDES_AFTER_DIR = "/tmp/slides_after"
os.makedirs(SLIDES_BEFORE_DIR, exist_ok=True)
os.makedirs(SLIDES_AFTER_DIR, exist_ok=True)

# Parse Tracklist
tracklist_path = os.path.join(VIDEO_DIR, "YOUTUBE_BEFORE_AFTER_TRACKLIST.txt")
with open(tracklist_path) as f:
    lines = f.readlines()

tracks = []
for l in lines:
    m = re.match(r'(\d+):(\d+)\s+-\s+(.+)', l.strip())
    if m:
        mins, secs, title = int(m.group(1)), int(m.group(2)), m.group(3)
        total_sec = mins * 60 + secs
        tracks.append((title, total_sec))

TOTAL_SEC = 469.4  # 7m 49.4s

track_info = []
for i in range(len(tracks)):
    title, start = tracks[i]
    end = tracks[i+1][1] if i+1 < len(tracks) else TOTAL_SEC
    dur = max(0.5, end - start)
    track_info.append((i+1, title, start, dur))

# Load Full Album Audio to extract exact waveforms
print("Loading master audio files for waveform computation...")
audio_after, sr_after = sf.read(os.path.join(VIDEO_DIR, "VX5600_Accolade_AFTER_Remastered_Album.flac"))
audio_before, sr_before = sf.read(os.path.join(VIDEO_DIR, "VX5600_Accolade_BEFORE_Original_Album.flac"))

# Fonts
font_title = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Bold.ttf', 76)
font_sub = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', 38)
font_head = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Bold.ttf', 32)
font_badge = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Bold.ttf', 25)
font_rev = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Bold.ttf', 24)
font_wave = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Bold.ttf', 34)

def compute_track_peaks(audio_data, sr, start_sec, dur_sec, n_bars=344):
    s0 = int(start_sec * sr)
    s1 = int((start_sec + dur_sec) * sr)
    chunk = audio_data[s0:s1]
    if chunk.ndim > 1:
        mono = np.mean(np.abs(chunk), axis=1)
    else:
        mono = np.abs(chunk)
    
    samples_per_bar = max(1, len(mono) // n_bars)
    peaks = []
    for i in range(n_bars):
        c = mono[i * samples_per_bar : (i + 1) * samples_per_bar]
        if len(c) > 0:
            # 96th percentile avoids 1-sample outliers and gives full rich visual dynamic range
            p = float(np.percentile(c, 96))
        else:
            p = 0.0
        peaks.append(p)
    
    peaks = np.array(peaks)
    max_p = np.max(peaks)
    if max_p > 0:
        peaks = peaks / max_p
    return peaks

def generate_card(idx, title, start_sec, dur_sec, is_remastered, out_path):
    if is_remastered:
        bg_color = (13, 17, 24)
        box_bg = (18, 24, 34)
        box_border = (35, 45, 62)
        center_line = (28, 38, 52)
        wave_color = (0, 240, 170)
        badge_bg = (20, 95, 70)
        dot_color = (80, 255, 180)
        badge_text = "REMASTERED 2026 • ANALOG TAPE WARMTH & TIGHT BASS"
        rev_text = "PROJECT REVISION: V4.2 (TIGHT MONO BASS)"
        rev_color = (100, 210, 255)
        accent = (80, 220, 180)
        wave_label_color = (100, 225, 200)
        peaks = compute_track_peaks(audio_after, sr_after, start_sec, dur_sec)
    else:
        bg_color = (24, 16, 14)
        box_bg = (34, 22, 18)
        box_border = (65, 42, 32)
        center_line = (45, 30, 24)
        wave_color = (255, 120, 50)
        badge_bg = (130, 45, 20)
        dot_color = (255, 90, 50)
        badge_text = "ORIGINAL 2009 AUDIO • 96 KBPS OEM FIRMWARE"
        rev_text = "REVISION: V0 (UNEDITED RAW ARCHIVE)"
        rev_color = (255, 160, 90)
        accent = (255, 140, 60)
        wave_label_color = (255, 160, 100)
        peaks = compute_track_peaks(audio_before, sr_before, start_sec, dur_sec)
        
    img = Image.new('RGB', (1920, 1080), color=bg_color)
    draw = ImageDraw.Draw(img)
    
    # Sleek dividing lines
    draw.line([(100, 240), (1820, 240)], fill=(45, 55, 75), width=2)
    draw.line([(100, 660), (1820, 660)], fill=(45, 55, 75), width=2)
    
    # Top Header Left
    draw.text((100, 75), "LG VX5600 \"ACCOLADE\" (2009) SOUNDTRACK ARCHIVE", fill=(170, 185, 205), font=font_head)
    
    # Revision in Upper Right Corner
    rev_bbox = font_rev.getbbox(rev_text)
    rev_w = rev_bbox[2] - rev_bbox[0]
    draw.rounded_rectangle([1820 - rev_w - 30, 68, 1820, 118], radius=6, fill=(30, 40, 55))
    draw.text((1820 - rev_w - 15, 80), rev_text, fill=rev_color, font=font_rev)
    
    # CENTERED BADGE PILL ("Remastered 2026..." or "Original 2009...")
    badge_bbox = font_badge.getbbox(badge_text)
    text_w = badge_bbox[2] - badge_bbox[0]
    pill_w = text_w + 70
    pill_x = (1920 - pill_w) // 2
    draw.rounded_rectangle([pill_x, 140, pill_x + pill_w, 195], radius=8, fill=badge_bg)
    draw.ellipse([pill_x + 20, 160, pill_x + 34, 174], fill=dot_color)
    draw.text((pill_x + 48, 153), badge_text, fill=(255, 255, 255), font=font_badge)
    
    # CENTERED TRACK METADATA (TRACK NUMBER & TIMESTAMP)
    mins = int(start_sec // 60)
    secs = int(start_sec % 60)
    time_str = f"START: {mins:02d}:{secs:02d}"
    meta_text = f"TRACK {idx:02d} OF {len(track_info)}    |    {time_str}"
    m_bbox = font_sub.getbbox(meta_text)
    m_w = m_bbox[2] - m_bbox[0]
    draw.text(((1920 - m_w) // 2, 295), meta_text, fill=accent, font=font_sub)
    
    # CENTERED SONG TITLE
    t_bbox = font_title.getbbox(title)
    t_w = t_bbox[2] - t_bbox[0]
    draw.text(((1920 - t_w) // 2, 370), title, fill=(255, 255, 255), font=font_title)
    
    # CENTERED SUBTITLE DETAIL
    sub_desc = "Official Verizon Wireless Flip Phone Ringtone"
    if "Fugue" in title:
        sub_desc = "Johann Sebastian Bach - Little Fugue in G minor (BWV 578)"
    elif "Arabic" in title:
        sub_desc = "Downtempo Middle-Eastern Fusion Synth Ringer"
    elif "Born to Dance" in title:
        sub_desc = "Eurodance Club Pop Synth Ringer"
    elif "Latin Party" in title:
        sub_desc = "Upbeat Festive Latin Salsa & Brass Ringer"
    elif "Ukulele" in title:
        sub_desc = "Acoustic Island Ukulele Melody"
    elif "Kingston" in title:
        sub_desc = "Reggae Sunburst Rhythm Ringer"
    elif "Retro Beat" in title:
        sub_desc = "80s Arcade Chiptune Beat"
        
    s_bbox = font_sub.getbbox(sub_desc)
    s_w = s_bbox[2] - s_bbox[0]
    draw.text(((1920 - s_w) // 2, 480), sub_desc, fill=(180, 195, 215), font=font_sub)
    
    # CENTERED AUDIO WAVEFORM SPECTRUM LABEL
    wave_label = "• AUDIO WAVEFORM SPECTRUM •"
    w_bbox = font_wave.getbbox(wave_label)
    w_w = w_bbox[2] - w_bbox[0]
    draw.text(((1920 - w_w) // 2, 680), wave_label, fill=wave_label_color, font=font_wave)
    
    # WAVEFORM FRAME / BACKDROP BOX
    draw.rounded_rectangle([90, 730, 1830, 1010], radius=12, fill=box_bg, outline=box_border, width=1)
    # Zero-crossing Center Baseline
    draw.line([(100, 870), (1820, 870)], fill=center_line, width=1)
    
    # DRAW 344 HIGH-DEF WAVEFORM BARS
    for i in range(len(peaks)):
        bx = 100 + i * 5
        h = max(3, int(peaks[i] * 115))
        draw.rounded_rectangle([bx, 870 - h, bx + 3, 870 + h], radius=1, fill=wave_color)
        
    img.save(out_path)

print("Generating all 19 BEFORE and 19 AFTER waveform slide cards...")
for idx, title, start, dur in track_info:
    generate_card(idx, title, start, dur, False, os.path.join(SLIDES_BEFORE_DIR, f"slide_{idx:02d}.png"))
    generate_card(idx, title, start, dur, True, os.path.join(SLIDES_AFTER_DIR, f"slide_{idx:02d}.png"))

def build_concat_file(slides_dir, out_txt):
    with open(out_txt, "w") as f:
        for idx, title, start, dur in track_info:
            slide_path = os.path.join(slides_dir, f"slide_{idx:02d}.png")
            f.write(f"file '{slide_path}'\n")
            f.write(f"duration {dur:.2f}\n")
        last_slide = os.path.join(slides_dir, f"slide_{len(track_info):02d}.png")
        f.write(f"file '{last_slide}'\n")

build_concat_file(SLIDES_BEFORE_DIR, "/tmp/concat_before.txt")
build_concat_file(SLIDES_AFTER_DIR, "/tmp/concat_after.txt")

def generate_playhead_filters(is_remastered):
    color_hex = "0x00f0aa" if is_remastered else "0xff7733"
    filters = []
    # Force 25 fps background ticking
    filters.append("fps=25")
    
    for idx, title, s, dur in track_info:
        e = s + dur
        # 1. Illuminated Played Audio Progress Tint
        filters.append(
            f"drawbox=x=100:y=735:w='1720*(t-{s:.2f})/{dur:.2f}':h=270:color={color_hex}@0.16:t=fill:enable='between(t,{s:.2f},{e:.2f})'"
        )
        # 2. Glowing aura around playhead cursor
        filters.append(
            f"drawbox=x='100+1720*(t-{s:.2f})/{dur:.2f}-4':y=735:w=10:h=270:color={color_hex}@0.45:t=fill:enable='between(t,{s:.2f},{e:.2f})'"
        )
        # 3. Crisp white vertical needle
        filters.append(
            f"drawbox=x='100+1720*(t-{s:.2f})/{dur:.2f}':y=732:w=3:h=276:color=white:t=fill:enable='between(t,{s:.2f},{e:.2f})'"
        )
        # 4. Top/Bottom Needle Caps
        filters.append(
            f"drawbox=x='100+1720*(t-{s:.2f})/{dur:.2f}-3':y=732:w=9:h=6:color=white:t=fill:enable='between(t,{s:.2f},{e:.2f})'"
        )
        filters.append(
            f"drawbox=x='100+1720*(t-{s:.2f})/{dur:.2f}-3':y=1002:w=9:h=6:color=white:t=fill:enable='between(t,{s:.2f},{e:.2f})'"
        )
        
    return ",".join(filters)

with open("/tmp/filters_after.txt", "w") as f:
    f.write(generate_playhead_filters(True))

with open("/tmp/filters_before.txt", "w") as f:
    f.write(generate_playhead_filters(False))

print("All slide cards and dynamic sweeping playhead filterchains generated!")
