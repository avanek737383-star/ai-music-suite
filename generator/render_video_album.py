import os
import re
import subprocess
from PIL import Image, ImageDraw, ImageFont

VIDEO_DIR = "/Users/avanek/Downloads/VX5600-Accolade"
SLIDES_BEFORE_DIR = "/tmp/slides_before"
SLIDES_AFTER_DIR = "/tmp/slides_after"
os.makedirs(SLIDES_BEFORE_DIR, exist_ok=True)
os.makedirs(SLIDES_AFTER_DIR, exist_ok=True)

# Parse Tracklist
with open(os.path.join(VIDEO_DIR, "YOUTUBE_BEFORE_AFTER_TRACKLIST.txt")) as f:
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

# Fonts
font_title = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Bold.ttf', 76)
font_sub = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', 38)
font_badge = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Bold.ttf', 25)
font_rev = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Bold.ttf', 24)
font_wave = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Bold.ttf', 34)

def generate_card(idx, title, start_sec, is_remastered, out_path):
    if is_remastered:
        bg_color = (13, 17, 24)
        badge_bg = (20, 95, 70)
        dot_color = (80, 255, 180)
        badge_text = "REMASTERED 2026 • ANALOG TAPE WARMTH & TIGHT BASS"
        rev_text = "PROJECT REVISION: V4.2 (TIGHT MONO BASS)"
        rev_color = (100, 210, 255)
        accent = (80, 220, 180)
        wave_label_color = (100, 225, 200)
    else:
        bg_color = (24, 16, 14)
        badge_bg = (130, 45, 20)
        dot_color = (255, 90, 50)
        badge_text = "ORIGINAL 2009 AUDIO • 96 KBPS OEM FIRMWARE"
        rev_text = "REVISION: V0 (UNEDITED RAW ARCHIVE)"
        rev_color = (255, 160, 90)
        accent = (255, 140, 60)
        wave_label_color = (255, 160, 100)
        
    img = Image.new('RGB', (1920, 1080), color=bg_color)
    draw = ImageDraw.Draw(img)
    
    # Sleek dividing lines
    draw.line([(100, 240), (1820, 240)], fill=(45, 55, 75), width=2)
    draw.line([(100, 660), (1820, 660)], fill=(45, 55, 75), width=2)
    
    # Top Header Left
    draw.text((100, 75), "LG VX5600 \"ACCOLADE\" (2009) SOUNDTRACK ARCHIVE", fill=(170, 185, 205), font=font_sub)
    
    # Revision in Upper Right Corner
    rev_bbox = font_rev.getbbox(rev_text)
    rev_w = rev_bbox[2] - rev_bbox[0]
    draw.rounded_rectangle([1820 - rev_w - 30, 68, 1820, 118], radius=6, fill=(30, 40, 55))
    draw.text((1820 - rev_w - 15, 80), rev_text, fill=rev_color, font=font_rev)
    
    # CENTERED BADGE PILL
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
    
    img.save(out_path)

print("Generating centered slide cards...")
for idx, title, start, dur in track_info:
    generate_card(idx, title, start, False, os.path.join(SLIDES_BEFORE_DIR, f"slide_{idx:02d}.png"))
    generate_card(idx, title, start, True, os.path.join(SLIDES_AFTER_DIR, f"slide_{idx:02d}.png"))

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
print("Centered slides & concat files ready!")
