import os
from pathlib import Path
import tempfile
import unittest

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import soundfile as sf

from apau_raincall.attacks.probes import cross_file_diff, voicing_gap
from apau_raincall.audio_ops import SR, decode, f0_track, integrated_loudness, ltas, pcm_hash, resample, true_peak, write_pcm24
from apau_raincall.build_u2_task import _format, _unique_mix_uses, reserve_beds
from apau_raincall.schemas import canonical_license, read_json
from apau_raincall.u2_spec import PACKAGE_ROOT, CATEGORIES, PILOT_FRAMES


class AudioOperationsTests(unittest.TestCase):
    def test_locked_rational_resampler_has_exact_frames_and_rate_accounting(self):
        source = np.arange(16000) / 16000
        speech = np.sin(2 * np.pi * 750 * source)
        result = resample(speech, 16000)
        self.assertEqual(len(result), 48000)
        truth = np.sin(2 * np.pi * 750 * np.arange(48000) / 48000)
        np.testing.assert_allclose(result[300:-300], truth[300:-300], atol=3e-5)
        self.assertEqual(resample(np.zeros((44100, 2)), 44100).shape, (48000, 2))

    def test_loudness_stereo_true_peak_and_power_average(self):
        time = np.arange(SR * 2) / SR
        tone = .10 * np.sin(2 * np.pi * 1000 * time)
        left = np.column_stack((tone, np.zeros(len(tone))))
        opposite = np.column_stack((tone, -tone))
        self.assertAlmostEqual(integrated_loudness(opposite), -20.0, delta=.15)
        self.assertAlmostEqual(integrated_loudness(left), -23.01, delta=.15)
        self.assertAlmostEqual(true_peak(opposite), -20.0, delta=.03)
        self.assertGreater(ltas(opposite)["1000"], -.01)

    def test_pcm24_is_tag_free_and_round_trips(self):
        (PACKAGE_ROOT / "work").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=PACKAGE_ROOT / "work") as tmp:
            target = Path(tmp) / "known.wav"
            expected = np.array([[-.6, .25], [0., .00005], [.73, -.4]])
            write_pcm24(target, expected)
            audio, sr = decode(target)
            self.assertEqual(sr, SR)
            self.assertEqual(sf.info(target).subtype, "PCM_24")
            self.assertEqual(len(target.read_bytes()), 44 + 6 * len(expected))
            self.assertEqual(target.read_bytes()[36:40], b"data")
            np.testing.assert_allclose(expected, audio, atol=1 / 8388608)

    def test_log_f0_tracks_stable_voicing_and_silence(self):
        time = np.arange(16000) / 16000
        x = .15 * np.sin(2 * np.pi * 117 * time) + .04 * np.sin(2 * np.pi * 234 * time)
        x[:1440] = 0
        t, pitch = f0_track(x, 16000)
        self.assertLess(abs(np.nanmedian(pitch) - 117), .25)
        self.assertTrue(np.isnan(pitch[t < .06]).all())

    def test_tail_probe_excludes_periodic_energy_beyond_impact_onset(self):
        seconds = np.arange(SR * 2) / SR
        carrier = .15 * np.sin(2 * np.pi * 173 * seconds)
        before = np.where((seconds > .31) & (seconds < .68), carrier, 0.)
        impact = np.where((seconds >= 1.) & (seconds < 1.2), carrier, 0.)
        with_gap = np.column_stack((before + impact, before + impact))
        feature = voicing_gap(with_gap, 1.)
        self.assertGreaterEqual(feature["pre_voicing_gap_s"], .27)
        self.assertGreater(feature["voiced_fraction_during"], .50)

    def test_cancellation_finds_delayed_inverted_copied_audio(self):
        rng = np.random.default_rng(3718)
        first = rng.normal(0, .02, (SR * 2, 2))
        second = np.roll(first, 131, axis=0) * -.72
        result = cross_file_diff(first, second, stretch=False)
        self.assertGreater(result["peak_correlation"], .93)
        self.assertLess(result["signed_correlation"], -.93)
        self.assertLess(result["residual_depth_db"], -35)

    def test_nonoverlap_is_half_open_and_pcm_based(self):
        index = {"s1": {"decoded_pcm_sha256": "one"}, "s2": {"decoded_pcm_sha256": "one"}}
        first = {"asset_id": "s1", "source_sample_range": [4, 30], "output_id": "one"}
        second = {"asset_id": "s2", "source_sample_range": [30, 90], "output_id": "two"}
        _unique_mix_uses([first, second], index)
        second["source_sample_range"][0] = 29
        with self.assertRaises(ValueError):
            _unique_mix_uses([first, second], index)

    def test_license_allowlist_distinguishes_versions_and_rights(self):
        self.assertEqual(canonical_license("http://creativecommons.org/publicdomain/zero/1.0/deed.en"), "CC0-1.0")
        self.assertEqual(canonical_license("https://creativecommons.org/licenses/by/4.0"), "CC-BY-4.0")
        for invalid in ["by-nc/4.0", "by-sa/4.0", "by/3.0", "sampling+/1.0", "by/4.0/extra"]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                canonical_license("https://creativecommons.org/licenses/" + invalid)

    def test_reserved_beds_cover_six_shorts_and_two_longs_without_output_overlap(self):
        source = {key: {"asset_id": key, "slots": ["rain_bed"], "native_sr": 48000,
                        "frames": 48000 * duration}
                  for key, duration in (("a", 110), ("b", 59), ("c", 39))}
        output = reserve_beds(source, [])
        self.assertEqual(output["allocated_seconds"], 168)
        self.assertTrue(output["all_eight_reserved"])
        for key in source:
            intervals = sorted(row["source_sample_range"] for row in output["slots"] if row["asset_id"] == key)
            self.assertTrue(all(left[1] <= right[0] for left, right in zip(intervals, intervals[1:])))


class RenderedPilotTests(unittest.TestCase):
    def test_published_pilot_wavs_match_manifest_if_present(self):
        root = PACKAGE_ROOT / "work" / "pilot"
        path = root / "pilot_manifest.json"
        if not path.is_file():
            self.skipTest("Build the real-source pilot to verify rendered files")
        manifest = read_json(path)
        self.assertEqual(manifest["frames"], PILOT_FRAMES)
        self.assertEqual(len(manifest["auditions"]), 12)
        self.assertEqual(set(manifest["pairs"]), set(CATEGORIES))
        self.assertEqual(manifest["cross_file_checks"]["pair_count"], 66)
        self.assertEqual(sum(pair["in_eight_file_matrix"] for pair in manifest["cross_file_checks"]["pairs"]), 28)
        self.assertEqual(manifest["source_window_overlap_count"], 0)
        for take in manifest["auditions"]:
            with self.subTest(file=take["file"]):
                self.assertEqual(pcm_hash(_format(root / take["file"])), take["decoded_pcm_sha256"])
                self.assertLessEqual(abs(take["lufs_i"] + 20), .5)
                self.assertLessEqual(take["dbtp_4x"], -1.5)


if __name__ == "__main__":
    unittest.main()
