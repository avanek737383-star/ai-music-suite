import os
import gc
import sys
import time
import logging
import shutil
import subprocess
import warnings
import threading
# Set before importing torch, including when app.py is run directly.
os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.6"
os.environ["PYTORCH_MPS_LOW_WATERMARK_RATIO"] = "0.4"
import numpy as np
import soundfile as sf
import torch
import gradio as gr
import transformers

# Suppress PyTorch macOS redirects notice, HuggingFace token warnings, and torchsde float interval warnings
logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(logging.ERROR)
os.environ["TOKENIZERS_PARALLELISM"] = "false"
transformers.logging.set_verbosity_error()
warnings.filterwarnings("ignore", category=UserWarning, module="torchsde")
warnings.filterwarnings("ignore", category=FutureWarning, module="diffusers")
# MusicGen's EnCodec dependency still uses this supported legacy PyTorch API.
warnings.filterwarnings("ignore", message=r".*torch\.nn\.utils\.weight_norm.*deprecated.*",
                        category=FutureWarning, module=r"torch\.nn\.utils\.weight_norm")


DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Using device: {DEVICE}")
if DEVICE == "mps":
    # Metal shares system RAM. Keep allocations at or below 6 GiB.
    mps_budget = min(6 * 1024 ** 3, torch.mps.recommended_max_memory() * 0.6)
    torch.mps.set_per_process_memory_fraction(float(mps_budget / torch.mps.recommended_max_memory()))
    print(f"Metal allocation limit: {mps_budget / 1024 ** 3:.1f} GiB")
generation_lock = threading.Lock()

# Find FFmpeg binary
FFMPEG_BIN = "/opt/homebrew/bin/ffmpeg"
if not os.path.exists(FFMPEG_BIN):
    FFMPEG_BIN = shutil.which("ffmpeg") or "ffmpeg"

stable_audio_pipe = None
musicgen_model = None
musicgen_processor = None
MUSICGEN_STEREO_ID = "facebook/musicgen-stereo-small"

GDRIVE_AUDITING_DIR = "/Users/avanek/Library/CloudStorage/GoogleDrive-avanek2005@gmail.com/My Drive/06. Music Auditing/AI Generated"
OUTPUT_DIR = GDRIVE_AUDITING_DIR if os.path.exists(GDRIVE_AUDITING_DIR) else os.path.expanduser("~/ai-music-generator/outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def _release_device_cache():
    gc.collect()
    if DEVICE == "mps":
        torch.mps.empty_cache()
    elif DEVICE == "cuda":
        torch.cuda.empty_cache()


def unload_models():
    global stable_audio_pipe, musicgen_model, musicgen_processor
    stable_audio_pipe = musicgen_model = musicgen_processor = None
    _release_device_cache()


def get_stable_audio_pipeline():
    global stable_audio_pipe, musicgen_model, musicgen_processor
    if stable_audio_pipe is None:
        musicgen_model = None
        musicgen_processor = None
        _release_device_cache()
        # Patch BrownianTreeNoiseSampler in diffusers to resolve torchsde boundary recursion bug on Apple Silicon MPS
        try:
            from diffusers.schedulers.scheduling_dpmsolver_sde import BrownianTreeNoiseSampler
            if not getattr(BrownianTreeNoiseSampler, "_mps_patched", False):
                orig_sampler_init = BrownianTreeNoiseSampler.__init__
                def patched_sampler_init(self, x, sigma_min, sigma_max, seed=None, transform=lambda x: x):
                    # Clamp interval boundaries so sigma_min <= 0.0 and sigma_max >= 505.0 to handle float rounding & zero final step
                    orig_sampler_init(self, x, min(float(sigma_min), 0.0), max(float(sigma_max), 505.0), seed=seed, transform=transform)
                BrownianTreeNoiseSampler.__init__ = patched_sampler_init
                BrownianTreeNoiseSampler._mps_patched = True
        except Exception as e:
            print(f"Notice: BrownianTreeNoiseSampler patch skipped: {e}")

        from diffusers import StableAudioPipeline
        print(f"Loading Stable Audio Open 1.0 onto {DEVICE}...")
        token = os.environ.get("HF_TOKEN")
        try:
            from huggingface_hub import hf_hub_download
            # Resolve the local snapshot directly. Some Hub versions consider a
            # cache incomplete just because optional README/license files are absent.
            cached_index = hf_hub_download(
                "stabilityai/stable-audio-open-1.0", "model_index.json",
                local_files_only=True)
            pipeline = StableAudioPipeline.from_pretrained(
                os.path.dirname(cached_index),
                torch_dtype=torch.float16 if DEVICE == "mps" else torch.float32,
                token=token, local_files_only=True)
        except OSError:
            print("Stable Audio cache is incomplete; downloading missing model files...")
            pipeline = StableAudioPipeline.from_pretrained(
                "stabilityai/stable-audio-open-1.0",
                torch_dtype=torch.float16 if DEVICE == "mps" else torch.float32, token=token)
        # The installed Oobleck VAE supports overlapping time-axis tiles. Decode
        # in bounded windows instead of expanding the full 47-second buffer.
        pipeline.vae.use_tiling = True
        pipeline.vae.tile_latent_min_length = 128
        pipeline.vae.tile_latent_overlap = 32
        stable_audio_pipe = pipeline.to(DEVICE)
        print("Stable Audio Open 1.0 loaded successfully!")
    return stable_audio_pipe


def get_musicgen_stereo():
    global stable_audio_pipe, musicgen_model, musicgen_processor
    if musicgen_model is None:
        stable_audio_pipe = None
        _release_device_cache()
        from transformers import AutoProcessor, MusicgenForConditionalGeneration
        print(f"Loading MusicGen Stereo Small onto {DEVICE}...")
        local_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "musicgen-stereo-small")
        source = local_dir if os.path.isfile(os.path.join(local_dir, ".ready")) else MUSICGEN_STEREO_ID
        processor = AutoProcessor.from_pretrained(source)
        model = MusicgenForConditionalGeneration.from_pretrained(
            source, torch_dtype=torch.float32,
            attn_implementation="eager",
        ).to(DEVICE).eval()
        musicgen_processor, musicgen_model = processor, model
    return musicgen_processor, musicgen_model


def generate_musicgen_audio(prompt, duration, guidance_scale, progress):
    from transformers.generation.stopping_criteria import StoppingCriteria, StoppingCriteriaList

    class GenerationProgress(StoppingCriteria):
        def __init__(self, input_length, total_steps, completed_samples, target_samples,
                     clip_sec, section_number):
            self.input_length = input_length
            self.total_steps = total_steps
            self.completed_samples = completed_samples
            self.target_samples = target_samples
            self.clip_sec = clip_sec
            self.section_number = section_number
            self.last_reported_step = 0

        def __call__(self, input_ids, scores, **kwargs):
            steps = input_ids.shape[-1] - self.input_length
            if steps - self.last_reported_step >= 10 or steps >= self.total_steps:
                self.last_reported_step = steps
                fraction = min(
                    1.0,
                    (self.completed_samples + self.clip_sec * steps / self.total_steps
                     * sampling_rate) / target_samples
                )
                progress(0.05 + 0.80 * fraction,
                         desc=section_status(fraction, self.section_number))
            return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)

    processor, model = get_musicgen_stereo()
    sampling_rate = model.config.audio_encoder.sampling_rate
    target_samples = int(round(duration * sampling_rate))
    audio_data = None
    total_chunks = 0
    # Stay below MusicGen's 30-second context; stereo uses the same 50 steps/s.
    while audio_data is None or len(audio_data) < target_samples:
        have = 0 if audio_data is None else len(audio_data)
        overlap = 0.0 if audio_data is None else 4.0
        clip_sec = min(28.0, max(10.0, (target_samples - have) / sampling_rate + overlap + 1.0))
        section = get_section_directive(have / target_samples)
        yield section_status(have / target_samples, total_chunks + 1)
        max_new_tokens = int(np.ceil(clip_sec * 50))
        inputs = processor(text=[f"{prompt}, {section}"], padding=True, return_tensors="pt").to(DEVICE)
        input_length = inputs["input_ids"].shape[-1]
        generation_progress = GenerationProgress(
            input_length, max_new_tokens, have, target_samples, clip_sec, total_chunks + 1)
        progress(0.05 + 0.80 * have / target_samples,
                 desc=section_status(have / target_samples, total_chunks + 1))
        with torch.no_grad():
            output = model.generate(**inputs, do_sample=True,
                                    guidance_scale=guidance_scale,
                                    max_new_tokens=max_new_tokens,
                                    stopping_criteria=StoppingCriteriaList([generation_progress]))
        segment = _stable_audio_tensor_to_numpy(output[0])
        del output, inputs
        _release_device_cache()
        segment = trim_segment_edges(segment[:int(round(clip_sec * sampling_rate))], sampling_rate)
        if segment.ndim != 2 or segment.shape[1] != 2:
            raise ValueError("MusicGen Stereo did not return two audio channels.")
        if len(segment) <= int((overlap + 1.0) * sampling_rate):
            raise ValueError("Generated segment has too little active audio to chain. Please retry.")
        audio_data = segment if audio_data is None else crossfade_append(
            audio_data, segment, sr=sampling_rate, fade_sec=4.0)
        total_chunks += 1
    return audio_data, sampling_rate, total_chunks


def section_status(fraction, number):
    sections = (
        (0.0, 0.16, "Intro"),
        (0.16, 0.45, "Main groove"),
        (0.45, 0.65, "Breakdown / bridge"),
        (0.65, 0.88, "Climax"),
        (0.88, 1.0, "Outro"),
    )
    fraction = min(1.0, max(0.0, fraction))
    start, end, name = next(
        (start, end, name)
        for start, end, name in sections
        if fraction < end or end == 1.0
    )
    section_percent = round((fraction - start) / (end - start) * 100)
    track_percent = round(fraction * 100)
    return (
        f"Section {number} · {name} — "
        f"{section_percent}% of section · {track_percent}% of track"
    )


def build_segment_prompt(prompt, directive, tokenizer, continuation=False):
    """Keep section instructions inside the text encoder's real token budget."""
    suffix = f", {directive}"
    if continuation:
        suffix += ", immediate instrumentation, continuous playing, no fade in or fade out"
    limit = int(tokenizer.model_max_length)
    # Some tokenizers advertise an unbounded sentinel instead of a real limit.
    if limit > 100000:
        limit = 128
    def tokens(text, special=True):
        return tokenizer.encode(text, add_special_tokens=special,
                                truncation=False, verbose=False)
    full_prompt = prompt.strip() + suffix
    if len(tokens(full_prompt)) <= limit:
        return full_prompt, False
    prompt_ids = tokens(prompt.strip(), special=False)
    keep = min(len(prompt_ids), limit - len(tokens(suffix)) - 2)
    while keep > 0:
        candidate = tokenizer.decode(prompt_ids[:keep], skip_special_tokens=True).strip() + suffix
        if len(tokens(candidate)) <= limit:
            return candidate, True
        keep -= 1
    raise ValueError("Section instructions exceed the model's prompt token limit.")

def _equal_power_blend(tail_a, head_b, rest_b):
    """RMS-match head_b to tail_a and return equal-power blended overlap + scaled remainder."""
    rms_a = np.sqrt(np.mean(tail_a**2)) + 1e-8
    rms_b = np.sqrt(np.mean(head_b**2)) + 1e-8
    gain = np.clip(rms_a / rms_b, 0.75, 1.35)

    head_b = head_b * gain
    rest_b = rest_b * gain

    fade_samples = len(tail_a)
    t = np.linspace(0.0, np.pi / 2.0, fade_samples, dtype=np.float32)
    fade_out = np.cos(t)
    fade_in = np.sin(t)
    if tail_a.ndim == 2:
        fade_out = fade_out[:, np.newaxis]
        fade_in = fade_in[:, np.newaxis]

    blended = (tail_a * fade_out) + (head_b * fade_in)
    return blended, rest_b


def crossfade_append(accum, next_seg, sr=44100, fade_sec=4.0):
    """
    Appends an independent audio segment (mono or stereo) onto accum using
    dynamic RMS matching and an equal-power crossfade across fade_sec seconds.
    """
    fade_samples = int(fade_sec * sr)
    if fade_samples <= 0 or len(accum) < fade_samples or len(next_seg) < fade_samples:
        return np.concatenate([accum, next_seg], axis=0)

    accum_head = accum[:-fade_samples]
    accum_tail = accum[-fade_samples:]
    next_head = next_seg[:fade_samples]
    next_tail = next_seg[fade_samples:]

    blended, next_tail = _equal_power_blend(accum_tail, next_head, next_tail)
    return np.concatenate([accum_head, blended, next_tail], axis=0)


def get_section_directive(prog_frac):
    """Return a musical arrangement directive based on timeline progression (0.0 to 1.0)."""
    if prog_frac < 0.16:
        return "intro section, subtle opening synthesizer chords, gentle filtered percussion build, establishing melodic motif, rising tension"
    elif prog_frac < 0.45:
        return "main groove drop, driving four-on-the-floor kick, catchy lead synth melody, punchy energetic bassline, continuing in exact same key, tempo, and instruments"
    elif prog_frac < 0.65:
        return "melodic breakdown bridge, drums drop out to lush emotional pads and piano chords, snare roll build-up rising toward the drop, continuing in exact same key, tempo, and melody"
    elif prog_frac < 0.88:
        return "climax anthem drop, peak celebratory energy, driving punchy rhythm, soaring lead hook, rich euphoric harmonies, continuing in exact same key and tempo"
    else:
        return "musical outro, smooth decay, gently tapering percussion and resolving synthesizer chords into silence, continuing in exact key"


def _stable_audio_tensor_to_numpy(audio_tensor):
    """Convert channel-first pipeline output to sample-first float32 audio."""
    audio = audio_tensor.detach().float().cpu().numpy()
    return audio.T if audio.ndim == 2 else audio


def trim_segment_edges(audio, sr):
    """Remove only near-silent clip edges, keeping interior musical pauses intact."""
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError("The model returned empty or invalid audio")
    mono_power = np.mean(audio ** 2, axis=1) if audio.ndim == 2 else audio ** 2
    hop = max(1, int(sr * 0.02))
    rms = np.sqrt(np.array([np.mean(mono_power[i:i + hop]) for i in range(0, len(audio), hop)]))
    threshold = max(10 ** (-50 / 20), float(np.max(rms)) * 10 ** (-32 / 20))
    active = np.flatnonzero(rms > threshold)
    if not len(active):
        raise ValueError("The model returned a silent segment; try generating again")
    start = max(0, int(active[0]) * hop - int(0.04 * sr))
    end = min(len(audio), (int(active[-1]) + 1) * hop + int(0.04 * sr))
    return audio[start:end].copy()


def saved_track_exists(file_path: str, output_dir: str = None) -> bool:
    """Return True if file_path exists as a regular file inside the active OUTPUT_DIR."""
    if not file_path or not os.path.isfile(file_path):
        return False
    target_dir = os.path.realpath(output_dir or OUTPUT_DIR)
    file_real = os.path.realpath(file_path)
    try:
        return os.path.commonpath([target_dir, file_real]) == target_dir
    except ValueError:
        return False


def move_to_trash(path_str: str) -> bool:
    """Moves a generated audio file safely to macOS Trash."""
    if not path_str or not os.path.exists(path_str):
        return False
    try:
        escaped = path_str.replace('"', '\\"')
        res = subprocess.run(
            ["osascript", "-e", f'tell application "Finder" to delete POSIX file "{escaped}"'],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False
        )
        if res.returncode == 0:
            return True
    except Exception:
        pass

    try:
        trash_dir = os.path.expanduser("~/.Trash")
        if os.path.exists(trash_dir):
            base_name = os.path.basename(path_str)
            dest = os.path.join(trash_dir, base_name)
            if os.path.exists(dest):
                name, ext = os.path.splitext(base_name)
                dest = os.path.join(trash_dir, f"{name}_{int(time.time())}{ext}")
            shutil.move(path_str, dest)
            return True
    except Exception as e:
        print(f"Fallback trash error for {path_str}: {e}")
    return False

def master_audio(
    input_wav_path,
    output_wav_path,
    stereo_widen=True,
    de_harsh=True,
    bass_boost=True
):
    """
    Studio-grade mastering engine via FFmpeg:
    - Eliminates harsh metallic quantizer noise & high-pitched ringing (3.8kHz, 7.5kHz, 11kHz notches + 12.5kHz lowpass)
    - Expands mono 32kHz sound into a wide, spacious EDM stereo field using Haas spatialization
    - Adds low-end warmth and punch (+2.8dB at 85Hz)
    - Applies soft true-peak limiting & broadcast loudness normalization (-14 LUFS, TP -1.0dB)
    - Upsamples cleanly to standard studio 44.1kHz 16-bit WAV
    """
    pre_filters = []
    if de_harsh:
        # Tame 3.8kHz mid harshness / resonance
        pre_filters.append("equalizer=f=3800:width_type=q:w=1.8:g=-3.0")
        # Tame 7.5kHz piercing sizzle
        pre_filters.append("equalizer=f=7500:width_type=q:w=1.5:g=-2.5")
        # Tame 11kHz EnCodec high-pitched quantization whistle
        pre_filters.append("equalizer=f=11000:width_type=q:w=1.2:g=-3.5")
        # Gentle lowpass at 12.5kHz to cut ultrasonic artifacts
        pre_filters.append("lowpass=f=12500")
    if bass_boost:
        pre_filters.append("bass=g=2.8:f=85:w=0.7")

    pre_filter_str = (",".join(pre_filters) + ",") if pre_filters else ""

    if stereo_widen:
        # Detect if input is already native stereo
        is_native_stereo = False
        try:
            info = sf.info(input_wav_path)
            is_native_stereo = (info.channels >= 2)
        except Exception:
            pass

        if is_native_stereo:
            # Native stereo: enhance width cleanly without artificial comb-filter delays
            filter_complex = (
                f"[0:a]{pre_filter_str}"
                "stereotools=mlev=0.95:slev=1.15,"
                "loudnorm=I=-14:TP=-1.0:LRA=9[out]"
            )
        else:
            # Mono input: apply smooth acoustic decorrelation without static Haas comb-filtering
            filter_complex = (
                f"[0:a]{pre_filter_str}asplit=2[l][r]; "
                "[r]aecho=0.8:0.7:16:0.25[rdel]; "
                "[l][rdel]amerge=inputs=2[stereo]; "
                "[stereo]stereotools=mlev=0.95:slev=1.15,"
                "loudnorm=I=-14:TP=-1.0:LRA=9[out]"
            )
        cmd = [
            FFMPEG_BIN, "-y",
            "-i", input_wav_path,
            "-filter_complex", filter_complex,
            "-map", "[out]",
            "-ar", "44100",
            output_wav_path
        ]
    else:
        post_filters = pre_filters + [
            "loudnorm=I=-14:TP=-1.0:LRA=9"
        ]
        cmd = [
            FFMPEG_BIN, "-y",
            "-i", input_wav_path,
            "-af", ",".join(post_filters),
            "-ar", "44100",
            output_wav_path
        ]

    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        return output_wav_path
    except Exception as e:
        print(f"FFmpeg mastering notice: {e}, falling back to raw audio.")
        return input_wav_path

def _generate_music_updates(
    prompt,
    duration,
    model_choice="stabilityai/stable-audio-open-1.0",
    guidance_scale=7.0,
    enable_mastering=True,
    enable_stereo=True,
    enable_deharsh=True,
    enable_bass_boost=True,
    progress=gr.Progress(track_tqdm=False)
):
    if not prompt or not prompt.strip():
        return None, "Please provide a description of the music you want to generate.", ""

    start_time = time.time()
    prompt_shortened = False
    try:
        duration = float(duration)
    except (TypeError, ValueError):
        return None, "Choose a duration between 10 and 300 seconds.", ""
    if not np.isfinite(duration) or not 10 <= duration <= 300:
        return None, "Choose a duration between 10 and 300 seconds.", ""

    if model_choice == "stabilityai/stable-audio-open-1.0":
        yield "Loading Stable Audio"
        try:
            pipe = get_stable_audio_pipeline()
        except Exception as e:
            err_msg = str(e)
            if "gated" in err_msg.lower() or "401" in err_msg or "authenticated" in err_msg.lower() or "restricted" in err_msg.lower():
                auth_notice = (
                    "⚠️ HuggingFace Authentication Required for Stable Audio Open 1.0:\n\n"
                    "• Model: stabilityai/stable-audio-open-1.0 is a gated model.\n"
                    "• Step 1: Open https://huggingface.co/stabilityai/stable-audio-open-1.0 in your browser and click 'Agree and access repository'.\n"
                    "• Step 2: In Terminal, run:\n"
                    "    export HF_TOKEN=\"hf_your_personal_access_token\"\n"
                    "  or run 'huggingface-cli login'.\n"
                    "• Step 3: Restart the server and try again!\n"
                )
                return None, auth_notice, ""
            raise e

        sampling_rate = pipe.vae.sampling_rate if hasattr(pipe, "vae") else 44100
        max_clip_sec = 45.0
        fade_sec = 4.0
        target_samples = int(round(duration * sampling_rate))
        audio_data = None
        total_chunks = 0
        # Count actual retained samples, rather than assuming each clip is fully active.
        # This fills time removed at quiet edges without inserting silence or looping music.
        while audio_data is None or len(audio_data) < target_samples:
            have = 0 if audio_data is None else len(audio_data)
            overlap = 0.0 if audio_data is None else fade_sec
            clip_sec = min(max_clip_sec, max(10.0, (target_samples - have) / sampling_rate + overlap + 1.0))
            section = get_section_directive(have / target_samples)
            yield section_status(have / target_samples, total_chunks + 1)
            seg_prompt, shortened = build_segment_prompt(
                prompt, section, pipe.tokenizer, continuation=audio_data is not None)
            prompt_shortened = prompt_shortened or shortened
            def update_stable_progress(step, timestep, latents):
                fraction = min(
                    1.0,
                    (have + clip_sec * (step + 1) / 28 * sampling_rate) / target_samples
                )
                progress(0.05 + 0.80 * fraction,
                         desc=section_status(fraction, total_chunks + 1))

            progress(0.05 + 0.80 * have / target_samples,
                     desc=section_status(have / target_samples, total_chunks + 1))
            with torch.no_grad():
                output = pipe(
                    prompt=seg_prompt,
                    negative_prompt="low quality, distorted, muffled, hiss, silence, long silent gaps",
                    audio_end_in_s=clip_sec,
                    num_inference_steps=28,
                    guidance_scale=guidance_scale or 7.0,
                    callback=update_stable_progress,
                    callback_steps=1
                )
            seg_audio = _stable_audio_tensor_to_numpy(output.audios[0])
            del output
            _release_device_cache()
            seg_audio = trim_segment_edges(seg_audio[:int(round(clip_sec * sampling_rate))], sampling_rate)
            if len(seg_audio) <= int((overlap + 1.0) * sampling_rate):
                raise ValueError("Generated segment has too little active audio to chain. Please retry.")
            audio_data = seg_audio if audio_data is None else crossfade_append(
                audio_data, seg_audio, sr=sampling_rate, fade_sec=fade_sec)
            total_chunks += 1
        progress(0.85, desc="Finalizing audio...")
    elif model_choice == MUSICGEN_STEREO_ID:
        yield "Loading MusicGen Stereo"
        audio_data, sampling_rate, total_chunks = yield from generate_musicgen_audio(
            prompt, duration, 3.0, progress)
    else:
        raise ValueError("Select Stable Audio Open 1.0 or MusicGen Stereo Small.")

    # Trim to exact requested duration
    target_samples = int(duration * sampling_rate)
    if len(audio_data) > target_samples:
        audio_data = audio_data[:target_samples]

    # Apply gentle micro fade-in (0.3s) to eliminate cold-start transient clicks
    fade_in_samples = int(0.3 * sampling_rate)
    if len(audio_data) > fade_in_samples:
        fade_in_curve = np.linspace(0.0, 1.0, fade_in_samples, dtype=np.float32)
        if audio_data.ndim == 2:
            audio_data[:fade_in_samples] *= fade_in_curve[:, np.newaxis]
        else:
            audio_data[:fade_in_samples] *= fade_in_curve

    # Apply musical smooth fade-out at the end to prevent abrupt song cutoff
    fade_out_sec = min(4.5, max(1.5, duration * 0.05)) if duration >= 20.0 else 0.5
    fade_out_samples = int(fade_out_sec * sampling_rate)
    if len(audio_data) > fade_out_samples:
        t = np.linspace(0.0, np.pi / 2.0, fade_out_samples, dtype=np.float32)
        fade_curve = np.cos(t)  # Equal-power smooth decay to silence
        if audio_data.ndim == 2:
            audio_data[-fade_out_samples:] *= fade_curve[:, np.newaxis]
        else:
            audio_data[-fade_out_samples:] *= fade_curve

    # Peak normalize to -1.0 dB to eliminate harsh digital clipping distortion
    peak = np.max(np.abs(audio_data))
    if peak > 0:
        target_peak = 0.891  # -1.0 dB peak
        audio_data = (audio_data / peak) * target_peak

    # Save final audio (mastered by default without leaving raw clutter)
    timestamp = int(time.time())

    if enable_mastering:
        yield "Mastering track"
        temp_raw_path = f"/tmp/music_{timestamp}_raw.wav"
        sf.write(temp_raw_path, audio_data, sampling_rate)

        progress(0.92, desc="Applying Studio Mastering (Stereo Widening, De-Harsh & True-Peak Limiter)...")
        mastered_filename = f"music_{timestamp}_mastered.wav"
        mastered_path = os.path.join(OUTPUT_DIR, mastered_filename)
        final_path = master_audio(
            temp_raw_path,
            mastered_path,
            stereo_widen=enable_stereo,
            de_harsh=enable_deharsh,
            bass_boost=enable_bass_boost
        )

        if final_path == mastered_path:
            mastering_status = "Studio Mastered (Stereo Widened, De-Harshed, -14 LUFS)"
            try:
                if os.path.exists(temp_raw_path):
                    os.remove(temp_raw_path)
            except Exception:
                pass
        else:
            fallback_filename = f"music_{timestamp}_raw.wav"
            final_path = os.path.join(OUTPUT_DIR, fallback_filename)
            sf.write(final_path, audio_data, sampling_rate)
            mastering_status = "Raw Audio (Mastering fallback)"
            try:
                if os.path.exists(temp_raw_path):
                    os.remove(temp_raw_path)
            except Exception:
                pass
    else:
        raw_filename = f"music_{timestamp}.wav"
        raw_path = os.path.join(OUTPUT_DIR, raw_filename)
        sf.write(raw_path, audio_data, sampling_rate)
        final_path = raw_path
        mastering_status = "Raw Audio (Mastering bypassed)"

    # Read final audio as int16 so Gradio doesn't emit float64 conversion warnings or rescale peak
    output_audio_data, final_sr = sf.read(final_path, dtype="int16")

    elapsed = time.time() - start_time
    actual_duration = len(output_audio_data) / final_sr
    total_mins = int(round(actual_duration) // 60)
    total_secs = int(round(actual_duration) % 60)
    time_str = f"{total_mins}m {total_secs}s" if total_mins > 0 else f"{int(round(actual_duration))}s"
    if "stable-audio" in model_choice:
        model_name = "Stable Audio Open 1.0 (Stability AI)"
        arch_name = (
            "Multi-Segment Equal-Power Crossfade Arranger"
            if total_chunks > 1
            else "Single-Pass Stereo DiT"
        )
    else:
        model_name = "MusicGen Stereo Small (Meta)"
        arch_name = "Stereo Autoregressive Transformer" + (
            " with Section Crossfades" if total_chunks > 1 else "")
    info = (
        f"✅ Generated {time_str} track in {elapsed:.1f}s ({total_chunks} segment{'s' if total_chunks > 1 else ''}).\n\n"
        f"- Architecture: {arch_name}\n"
        f"- Model: {model_name} (Apple Silicon MPS)\n"
        f"- Audio Mode: {mastering_status}\n"
        f"- Saved file: `{final_path}`"
    )
    if prompt_shortened:
        info += "\n- Prompt: shortened the music description to fit the text encoder; section instructions were preserved."

    progress(1.0, desc="Complete!")
    return (final_sr, output_audio_data), info, final_path


def generate_music_updates(*args, **kwargs):
    """Serialize all callers and release model weights even after failed jobs."""
    if not generation_lock.acquire(blocking=False):
        return None, "Another track is being generated. Wait for it to finish.", ""
    try:
        return (yield from _generate_music_updates(*args, **kwargs))
    except RuntimeError as exc:
        if "out of memory" not in str(exc).lower():
            raise
        return None, "Generation stopped at the memory limit to protect your Mac. Close other memory-heavy apps before retrying.", ""
    finally:
        try:
            unload_models()
        finally:
            generation_lock.release()


def generate_music(*args, **kwargs):
    """Synchronous entry point for scripts and audio regression checks."""
    updates = generate_music_updates(*args, **kwargs)
    while True:
        try:
            next(updates)
        except StopIteration as completed:
            return completed.value


def stream_music(prompt, duration, model_choice, progress=gr.Progress(track_tqdm=False)):
    updates = generate_music_updates(prompt, duration, model_choice, progress=progress)
    while True:
        try:
            section = next(updates)
            yield None, "", "", section
        except StopIteration as completed:
            audio, info, path = completed.value
            yield audio, info, path, "Complete" if path else "Ready"
            break

# UI Theme & Styling
custom_css = """
.container { max-width: 1000px; margin: auto; padding: 10px; }
.output-audio { margin-top: 15px; }
.genre-btn { margin: 2px; font-size: 0.85rem; }
.preset-time-btn { margin: 2px; }
.section-status { text-align: right; overflow-wrap: anywhere; }
"""

with gr.Blocks(title="Local AI Music Studio") as demo:
    gr.Markdown(
        """
        # 🎵 Local AI Music Studio (Overhauled Studio Edition)
        Powered by **Stable Audio Open 1.0** and **Meta MusicGen Stereo**, running locally on Apple Silicon Metal (MPS).
        Featuring **Section-Guided Crossfades**, **De-Harshing Filters**, and **Studio Stereo Mastering**.
        """
    )

    with gr.Row():
        with gr.Column(scale=3):
            prompt = gr.Textbox(
                label="Song Description / Prompt",
                value="Uplifting melodic EDM anthem, euphoric NCS style, punchy 124 bpm four-on-the-floor kick, bright bouncy piano chords, soaring supersaw synth lead, driving melodic bassline, crisp snappy claps, motivational energy, clean festival master",
                placeholder="e.g. High-energy festival EDM track with punchy kick, crisp snare, driving synth lead, rolling sub-bass, 128 bpm",
                lines=3
            )

            gr.Markdown("**⚡ Quick EDM & Genre Inspiration (Click to load prompt):**")
            with gr.Row():
                btn_edm = gr.Button("🔥 Festival EDM / Drop", size="sm", elem_classes=["genre-btn"])
                btn_synth = gr.Button("🌆 Retro Synthwave", size="sm", elem_classes=["genre-btn"])
                btn_dnb = gr.Button("🚀 Liquid Drum & Bass", size="sm", elem_classes=["genre-btn"])
            with gr.Row():
                btn_house = gr.Button("🌴 Melodic Deep House", size="sm", elem_classes=["genre-btn"])
                btn_lofi = gr.Button("☕ Lo-Fi Chill Beats", size="sm", elem_classes=["genre-btn"])
                btn_cyber = gr.Button("🌌 Cyberpunk Industrial", size="sm", elem_classes=["genre-btn"])

            with gr.Row():
                duration = gr.Number(
                    minimum=10,
                    maximum=300,
                    value=180,
                    step=5,
                    label="Track Duration (seconds) — Crossfaded sections",
                    precision=0,
                    interactive=False
                )

            with gr.Row():
                btn_60 = gr.Button("60s (1 Min)", size="sm", elem_classes=["preset-time-btn"])
                btn_180 = gr.Button("180s (3 Min)", size="sm", elem_classes=["preset-time-btn"])
                btn_300 = gr.Button("300s (5 Min)", size="sm", elem_classes=["preset-time-btn"])

            model_choice = gr.Dropdown(
                choices=[
                    ("🌊 Stable Audio Open 1.0 (Stereo DiT • Multi-Segment • Stability AI)", "stabilityai/stable-audio-open-1.0"),
                    ("🎵 MusicGen Stereo Small (Native Stereo • Meta)", MUSICGEN_STEREO_ID)
                ],
                value="stabilityai/stable-audio-open-1.0",
                label="AI Music Model"
            )
            generate_btn = gr.Button("🚀 Generate Studio Track", variant="primary", size="lg")

        with gr.Column(scale=2):
            with gr.Group():
                section_text = gr.Markdown("Ready", elem_classes=["section-status"])
                output_audio = gr.Audio(label="Generated Track", type="numpy", elem_classes=["output-audio"])
                status_text = gr.Markdown("")
            last_saved_file = gr.State(value="")

            with gr.Row():
                btn_trash = gr.Button("🗑️ Move Track to Trash", size="sm", variant="stop", visible=False)

            gr.Markdown(
                """
                ### 💡 Pro Tips for EDM Generation:
                1. **Avoid Generic Prompts**: Include tempo, instruments, and style (e.g. *punchy 128 bpm kick*, *crisp snappy snare*, *sawtooth lead*).
                2. **Model Choice**: Choose **Stable Audio Open 1.0** or **Meta MusicGen Stereo Small**, running locally on Apple Silicon.
                """
            )

    # Preset duration buttons
    btn_60.click(fn=lambda: 60, outputs=[duration])
    btn_180.click(fn=lambda: 180, outputs=[duration])
    btn_300.click(fn=lambda: 300, outputs=[duration])

    # Genre prompt fillers
    btn_edm.click(
        fn=lambda: "Uplifting melodic EDM anthem, euphoric NCS style, punchy 124 bpm four-on-the-floor kick, bright bouncy piano chords, soaring supersaw synth lead, driving melodic bassline, crisp snappy claps, motivational energy, clean festival master",
        outputs=[prompt]
    )
    btn_synth.click(
        fn=lambda: "80s retro synthwave, driving analog synth bassline, punchy gated reverb snare, lush neon synthesizers, vintage drum machine, cinematic night drive, 115 bpm",
        outputs=[prompt]
    )
    btn_dnb.click(
        fn=lambda: "High-energy liquid drum and bass, 174 bpm, crisp snappy amen breakbeat, deep warm 808 reese bassline, atmospheric vocal chops, clean wide studio mix",
        outputs=[prompt]
    )
    btn_house.click(
        fn=lambda: "Uplifting melodic deep house, punchy kick drum, rhythmic piano chords, plucky synth melody, warm groovy bassline, clean studio mix, 124 bpm",
        outputs=[prompt]
    )
    btn_lofi.click(
        fn=lambda: "Relaxing 90s lo-fi hip hop beat, smooth Fender Rhodes chords, warm analog sub-bass, relaxed acoustic drums, dusty vinyl warmth, 85 bpm",
        outputs=[prompt]
    )
    btn_cyber.click(
        fn=lambda: "Dark futuristic cyberpunk electro, heavy distorted industrial bass, aggressive synth stabs, punchy electronic drums, cinematic tension, 130 bpm",
        outputs=[prompt]
    )

    def trash_file_handler(file_path):
        if not saved_track_exists(file_path):
            return None, "No file to trash or file already removed.", ""
        success = move_to_trash(file_path)
        if success:
            return None, f"🗑️ Moved to macOS Trash:\n{os.path.basename(file_path)}", ""
        else:
            return None, f"⚠️ Could not move file to Trash:\n{file_path}", file_path

    def prune_missing_track(file_path):
        if file_path and not saved_track_exists(file_path):
            return None, "", "", gr.update(visible=False), "Ready"
        if not file_path:
            return gr.skip(), gr.skip(), gr.skip(), gr.update(visible=False), gr.skip()
        return gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip()

    btn_trash.click(
        fn=trash_file_handler,
        inputs=[last_saved_file],
        outputs=[output_audio, status_text, last_saved_file]
    ).then(fn=lambda: "Ready", outputs=[section_text])

    last_saved_file.change(
        fn=lambda path: gr.update(visible=saved_track_exists(path)),
        inputs=[last_saved_file],
        outputs=[btn_trash]
    )

    output_check_timer = gr.Timer(value=2.0)
    demo.load(
        fn=prune_missing_track,
        inputs=[last_saved_file],
        outputs=[output_audio, status_text, last_saved_file, btn_trash, section_text],
        queue=False,
        show_progress="hidden"
    )
    output_check_timer.tick(
        fn=prune_missing_track,
        inputs=[last_saved_file],
        outputs=[output_audio, status_text, last_saved_file, btn_trash, section_text],
        queue=False,
        show_progress="hidden"
    )

    generate_btn.click(
        fn=lambda: (None, "", "", "Preparing generation", gr.update(interactive=False)),
        inputs=[],
        outputs=[output_audio, status_text, last_saved_file, section_text, generate_btn],
        queue=False
    ).then(
        fn=stream_music,
        inputs=[
            prompt,
            duration,
            model_choice
        ],
        outputs=[output_audio, status_text, last_saved_file, section_text]
    ).then(fn=lambda: gr.update(interactive=True), outputs=[generate_btn])

demo.queue(max_size=2, default_concurrency_limit=1)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7861, inbrowser=False, theme=gr.themes.Soft(primary_hue="purple"), css=custom_css)
