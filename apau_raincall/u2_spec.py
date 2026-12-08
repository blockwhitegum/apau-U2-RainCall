"""Frozen RainCall identifiers and delivery limits."""

from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
CURATION = Path(__file__).with_name("source_selection.json")
FLEURS_COMMIT = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
FLEURS_BASE = f"https://huggingface.co/datasets/google/fleurs/resolve/{FLEURS_COMMIT}"
FLEURS_CONFIG = "cmn_hans_cn"
FSD_RECORD = "4060432"
FSD_PAGE = f"https://zenodo.org/records/{FSD_RECORD}"
SLR_PAGE = "https://www.openslr.org/28/"
SLR_URL = "https://openslr.trmal.net/resources/28/rirs_noises.zip"
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
COMMONS_UA = "APAU-RainCall/0.1 (audio research and Wikimedia Commons source attribution)"
CATEGORIES = ("PROP", "ROUTE", "TAIL", "DOOR", "PAUSE", "BG")
# Multiple recordings are required where two versions need independent event takes.
MINIMUM_SLOTS = {
    "keys": 2, "cup": 2, "metal_decoy": 2, "latch": 2, "door": 2, "steps": 2, "wet_steps": 2,
    "vibration": 1, "connection": 1, "busy": 2, "clock": 2, "heart": 2,
    "thunder": 2, "traffic": 2, "crowd": 2, "rain_bed": 2, "rir": 2,
}
OBSERVATIONS = {
    "PROP": ("KEY_AT_GRAB", "CUP_AT_GRAB"),
    "ROUTE": ("ROLE_ON_ASSIGNED_BUS", "ROLE_ON_OTHER_BUS"),
    "TAIL": ("WORD_CORE_CLEAR", "WORD_CORE_MASKED"),
    "DOOR": ("RAIN_AT_DOOR_LEAF", "RAIN_AT_FALSE_CUE"),
    "PAUSE": ("CLOCK_IN_HOLD", "HEART_IN_HOLD"),
    "BG": ("REMOTE_BED_ENDS", "REMOTE_BED_PERSISTS"),
}
ACTIONS = {
    "PROP": ("REPLACE_PROP", "KEY_ACTION"),
    "ROUTE": ("RESTORE_ROUTE", "LOCAL_VOICE"),
    "TAIL": ("CLEAR_WORD", "WORD_END"),
    "DOOR": ("RETIME_RAIN", "DOOR_ACTION"),
    "PAUSE": ("RESTORE_PAUSE", "HEARTBEAT"),
    "BG": ("CUT_REMOTE_BG", "ROOM_BED"),
}
PILOT_SECONDS = 12
PILOT_FRAMES = 576000
LUFS_TARGET = -20.0
LUFS_TOLERANCE = .5
MAX_DBTP = -1.5
MAX_OCTAVE_DELTA_DB = 2.0
MIX_IDS = tuple(f"mix_{i:02d}" for i in range(1, 7))
SCENE_IDS = ("scene_01", "scene_02")
FILE_SECONDS = dict.fromkeys(MIX_IDS, 12) | dict.fromkeys(SCENE_IDS, 48)
WINDOW_MS = ((2000, 7000), (9000, 14000), (16000, 21000), (23000, 28000),
             (30000, 35000), (36000, 41000))
WINDOW_IDS = tuple(f"w{i}" for i in range(1, 7))
ORDER_IDS = tuple(f"C{i}" for i in range(1, 6))
VERDICTS = ("OK", *CATEGORIES)
PROTECT = ("LOCAL_VOICE", "REMOTE_VOICE", "WORD_END", "ROOM_BED", "STREET_BED",
           "DOOR_ACTION", "CLOCK", "HEARTBEAT", "KEY_ACTION")
EVIDENCE_MIN_MS = 120
EVIDENCE_MAX_MS = 1500
ANCHOR_TOLERANCE_MS = 200
DEAF_LIMITS = {"final_score": 30.0, "raw_score": 35.0, "gross_uncascaded": 35.0}
COUNTERFACTUAL_AUC_LIMIT = .65
_CANCELLATION_PROBES = ("cancellation_residual", "cancellation_similarity")
_SPATIAL_PROBES = ("spatial_ms_shift", "spatial_corr_shift", "spatial_ild_shift", "hf_shift", "rms_shift", "centroid_shift")
COUNTERFACTUAL_PROBES = {
    "PROP": (*_SPATIAL_PROBES, *_CANCELLATION_PROBES),
    "ROUTE": ("F0xHF", "mfcc_hf_joint", "mfcc_speaker_cluster_bus", "early_late_reflection_turn", "f0_delta",
              "hf_delta", *_CANCELLATION_PROBES),
    "TAIL": ("pre_voicing_gap_s", "pre_level_delta_db", "voiced_fraction_before", "voiced_fraction_during",
             *_CANCELLATION_PROBES),
    "DOOR": (*_SPATIAL_PROBES, *_CANCELLATION_PROBES),
    "PAUSE": ("pause_rms", "pause_modulation", "pause_speech_power", "pause_pulse_2_11", "early_late_energy",
              *_CANCELLATION_PROBES),
    "BG": ("hangup_energy", "hangup_modulation", "hangup_2_11_hz", "speech_band_power", "mel_color",
           "voiced_fraction", "post_rms", *_CANCELLATION_PROBES),
}
LEGAL_BYTES = {
    "CC0-1.0.txt": (
        "https://creativecommons.org/publicdomain/zero/1.0/legalcode.txt",
        "a2010f343487d3f7618affe54f789f5487602331c0a8d03f49e9a7c547cf0499"),
    "CC-BY-4.0.txt": (
        "https://creativecommons.org/licenses/by/4.0/legalcode.txt",
        "9ba9550ad48438d0836ddab3da480b3b69ffa0aac7b7878b5a0039e7ab429411"),
    "Apache-2.0.txt": (
        "https://www.apache.org/licenses/LICENSE-2.0.txt",
        "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"),
}
