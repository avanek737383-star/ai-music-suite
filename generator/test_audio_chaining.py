"""Audio regression checks, using stub generation so no model download is needed."""
import ast
import contextlib
import os
from pathlib import Path
import tempfile
import time
import threading
from types import SimpleNamespace
import unittest
import numpy as np
import soundfile as sf


def functions_from(path, names, namespace):
    tree = ast.parse(path.read_text())
    selected = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace


class WordTokenizer:
    model_max_length = 128

    def encode(self, text, add_special_tokens=True, **kwargs):
        return text.split() + (['</s>'] if add_special_tokens else [])

    def decode(self, tokens, **kwargs):
        return ' '.join(tokens)


class AudioChainingTests(unittest.TestCase):
    def setUp(self):
        self.ns = functions_from(Path(__file__).with_name('app.py'), {
            '_equal_power_blend', 'crossfade_append', 'trim_segment_edges',
            'get_section_directive', '_stable_audio_tensor_to_numpy', 'generate_music',
            'generate_musicgen_audio', 'generate_music_updates', '_generate_music_updates', 'section_status', 'stream_music',
            'build_segment_prompt', 'saved_track_exists'
        }, dict(np=np, sf=sf, os=os, time=time,
                torch=SimpleNamespace(no_grad=contextlib.nullcontext),
                gr=SimpleNamespace(Progress=lambda **kw: lambda *a, **k: None)))
        self.ns['MUSICGEN_STEREO_ID'] = 'facebook/musicgen-stereo-small'
        self.ns['generation_lock'] = threading.Lock()
        self.ns['unload_models'] = lambda: None
        self.ns['_release_device_cache'] = lambda: None

    def test_memory_error_unloads_models_and_unlocks(self):
        released = []
        self.ns['unload_models'] = lambda: released.append(True)
        def fail(*args, **kwargs):
            yield 'Loading'
            raise RuntimeError('MPS backend out of memory')
        self.ns['_generate_music_updates'] = fail
        audio, info, path = self.ns['generate_music']('test', 60)
        self.assertIsNone(audio)
        self.assertIn('memory limit', info)
        self.assertEqual(released, [True])
        self.assertFalse(self.ns['generation_lock'].locked())

    def test_concurrent_request_cannot_start_a_second_model(self):
        self.ns['generation_lock'].acquire()
        try:
            audio, info, path = self.ns['generate_music']('test', 60)
            self.assertIsNone(audio)
            self.assertIn('Another track', info)
            self.assertTrue(self.ns['generation_lock'].locked())
        finally:
            self.ns['generation_lock'].release()

    def test_closed_generation_releases_models_and_lock(self):
        released = []
        self.ns['unload_models'] = lambda: released.append(True)
        def wait(*args, **kwargs):
            yield 'Generating'
        self.ns['_generate_music_updates'] = wait
        updates = self.ns['generate_music_updates']('test', 60)
        self.assertEqual(next(updates), 'Generating')
        self.assertTrue(self.ns['generation_lock'].locked())
        updates.close()
        self.assertEqual(released, [True])
        self.assertFalse(self.ns['generation_lock'].locked())

    def test_edges_trimmed_but_interior_pause_kept(self):
        audio = np.r_[np.zeros(1000), np.ones(2000)*.2, np.zeros(1000),
                      np.ones(2000)*.2, np.zeros(1000)]
        clean = self.ns['trim_segment_edges'](audio, 1000)
        self.assertLess(len(clean), len(audio))
        self.assertTrue(np.all(clean[2040:3040] == 0))
        with self.assertRaises(ValueError):
            self.ns['trim_segment_edges'](np.zeros(1000), 1000)

    def test_stereo_crossfade_has_expected_length_and_energy(self):
        a = np.ones((45000, 2), dtype=np.float32)*.2
        joined = self.ns['crossfade_append'](a, a, sr=1000, fade_sec=4)
        self.assertEqual(joined.shape, (86000, 2))
        self.assertEqual(joined.dtype, np.float32)
        self.assertGreaterEqual(np.min(joined), .199)
        self.assertTrue(np.isfinite(joined).all())

    def test_long_generation_refills_trimmed_time(self):
        calls = []
        class Tensor:
            def __init__(self, value): self.value = value
            def detach(self): return self
            def float(self): return self
            def cpu(self): return self
            def numpy(self): return self.value
        def pipeline(**kw):
            duration = kw['audio_end_in_s']
            calls.append(duration)
            # Quiet edges plus extra decoder padding beyond requested length.
            audio = np.zeros((2, int(duration*1000)+3000), dtype=np.float32)
            audio[:, 2000:int(duration*1000)-2500] = .2
            return SimpleNamespace(audios=[Tensor(audio)])
        pipeline.vae = SimpleNamespace(sampling_rate=1000)
        pipeline.tokenizer = WordTokenizer()
        self.ns['get_stable_audio_pipeline'] = lambda: pipeline
        with tempfile.TemporaryDirectory() as folder:
            self.ns['OUTPUT_DIR'] = folder
            (sr, audio), info, path = self.ns['generate_music'](
                'test music', 180, enable_mastering=False)
            self.assertEqual(audio.shape, (180000, 2))
            self.assertEqual(sr, 1000)
            # No silent inserted boundary between intro and final fade.
            self.assertGreater(np.min(np.abs(audio[1000:-9000])), 100)
            self.assertTrue(all(d <= 45 for d in calls))
            self.assertGreater(len(calls), 4)

    def test_musicgen_stereo_long_track_and_metadata(self):
        calls = []
        class Tensor:
            def detach(self): return self
            def float(self): return self
            def cpu(self): return self
            def numpy(self): return self.value
        class Inputs(dict):
            def __init__(self):
                super().__init__(input_ids=np.zeros((1, 1), dtype=np.int64))

            def to(self, device): return self
        def processor(**kwargs): return Inputs()
        def generate(**kwargs):
            tokens = kwargs['max_new_tokens']
            calls.append(tokens)
            tensor = Tensor()
            tensor.value = np.ones((2, tokens * 20), dtype=np.float32) * .2
            return [tensor]
        model = SimpleNamespace(config=SimpleNamespace(
            audio_encoder=SimpleNamespace(sampling_rate=1000)), generate=generate)
        self.ns['get_musicgen_stereo'] = lambda: (processor, model)
        self.ns['DEVICE'] = 'cpu'
        with tempfile.TemporaryDirectory() as folder:
            self.ns['OUTPUT_DIR'] = folder
            (sr, audio), info, path = self.ns['generate_music'](
                'test music', 60, model_choice=self.ns['MUSICGEN_STEREO_ID'],
                enable_mastering=False)
            self.assertEqual(audio.shape, (60000, 2))
            self.assertEqual(sr, 1000)
            self.assertIn('MusicGen Stereo Small (Meta)', info)
            self.assertGreater(len(calls), 1)
            self.assertTrue(all(tokens <= 1400 for tokens in calls))

    def test_invalid_duration_rejected_before_loading_model(self):
        for duration in (None, '', 0, 301, float('nan')):
            audio, info, path = self.ns['generate_music']('test', duration)
            self.assertIsNone(audio)
            self.assertIn('between 10 and 300', info)

    def test_section_updates_stream_before_final_track(self):
        final_audio = (32000, np.ones((320, 2), dtype=np.int16))
        def updates(*args, **kwargs):
            yield 'Loading MusicGen Stereo'
            yield self.ns['section_status'](0, 1)
            yield self.ns['section_status'](.5, 2)
            yield 'Mastering track'
            return final_audio, 'Generated track', '/tmp/test.wav'
        self.ns['generate_music_updates'] = updates
        events = list(self.ns['stream_music']('test', 60, 'facebook/musicgen-stereo-small'))
        self.assertEqual([event[3] for event in events], [
            'Loading MusicGen Stereo',
            'Section 1 · Intro — 0% of section · 0% of track',
            'Section 2 · Breakdown / bridge — 25% of section · 50% of track',
            'Mastering track', 'Complete'])
        self.assertTrue(all(event[0] is None for event in events[:-1]))
        self.assertIs(events[-1][0], final_audio)
        self.assertEqual(events[-1][2], '/tmp/test.wav')

    def test_section_status_reports_local_and_track_progress(self):
        status = self.ns['section_status']
        self.assertEqual(
            status(0.305, 2),
            'Section 2 · Main groove — 50% of section · 30% of track')
        self.assertEqual(
            status(1.0, 5),
            'Section 5 · Outro — 100% of section · 100% of track')

    def test_prompt_budget_preserves_section_and_continuity(self):
        tokenizer = WordTokenizer()
        for fraction in (0, .25, .5, .75, .95):
            directive = self.ns['get_section_directive'](fraction)
            prompt, shortened = self.ns['build_segment_prompt'](
                'piano drums bass ' * 100, directive, tokenizer, continuation=True)
            self.assertLessEqual(len(tokenizer.encode(prompt)), 128)
            self.assertIn(directive, prompt)
            self.assertTrue(prompt.endswith('no fade in or fade out'))
            self.assertTrue(shortened)
        original, shortened = self.ns['build_segment_prompt'](
            'piano music', 'intro', tokenizer)
        self.assertEqual(original, 'piano music, intro')
        self.assertFalse(shortened)

    def test_saved_track_exists_requires_file_inside_output_dir(self):
        with tempfile.TemporaryDirectory() as folder:
            out_dir = Path(folder) / 'output'
            other_dir = Path(folder) / 'other'
            out_dir.mkdir()
            other_dir.mkdir()
            self.ns['OUTPUT_DIR'] = str(out_dir)

            track = out_dir / 'song.wav'
            track.write_bytes(b'wav')
            outside = other_dir / 'outside.wav'
            outside.write_bytes(b'wav')

            self.assertTrue(self.ns['saved_track_exists'](str(track)))
            self.assertFalse(self.ns['saved_track_exists'](str(outside)))
            self.assertFalse(self.ns['saved_track_exists'](''))
            self.assertFalse(self.ns['saved_track_exists'](str(out_dir)))

            track.unlink()
            self.assertFalse(self.ns['saved_track_exists'](str(track)))


if __name__ == '__main__':
    unittest.main()
