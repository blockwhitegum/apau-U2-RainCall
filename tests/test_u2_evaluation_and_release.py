from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from apau_raincall.answer_extract import extract, recut
from apau_raincall.baselines import invert_mapping, preregister, remap
from apau_raincall.distribution import (PUBLIC, copy_candidate, validate_attack_report, validate_candidate,
                                        validate_counterfactuals)
from apau_raincall.eval_u2 import _run, evaluate, optimal_match, position_match, stage3, valid_evidence
from apau_raincall.listening import verify_listening
from apau_raincall.schemas import atomic_bytes, read_json, strict_json, write_json
from apau_raincall.task_media import TASK_RECIPE, _gt_answer, _truth
from apau_raincall.u2_spec import COUNTERFACTUAL_PROBES, FILE_SECONDS, MIX_IDS, PACKAGE_ROOT, WINDOW_IDS
from apau_raincall.u2_task_text import rubric


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.truth = _truth(read_json(TASK_RECIPE))
        cls.spec = rubric(cls.truth)

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.answer = self.root / "answer.json"
        self.report = self.root / "report.md"
        self.gold = _gt_answer(self.truth)

    def score(self, data, report=None):
        write_json(self.answer, data)
        if report is not None:
            atomic_bytes(self.report, report.encode("utf-8"))
        return _run(extract(self.answer, self.report if report is not None else None), self.truth, self.spec, None)

    def test_gold_and_route_weights(self):
        score = self.score(self.gold)
        self.assertEqual([score[key] for key in ("gross_uncascaded", "raw_score", "final_score")], [100, 100, 100])
        self.assertEqual(score["deductions"], {"D_FP": 0, "D_HEDGE": 0})
        self.assertEqual(sum(a["weight"] for a in self.spec["atoms"].values() if a["route"] == "PROGRAM"), 70)

    def test_same_anchor_hedge_keeps_json_and_text_branches(self):
        risk = next(key for key, row in self.truth["mixes"].items() if row["verdict"] == "BG")
        case = self.gold["part_b"]["events"][0]
        left, right = case["evidence"]["span_ms"]
        reply = (f"明确放行 {risk}\n"
                 f"scene_01 BG [{left},{right}] REMOTE_BED_PERSISTS")
        score = self.score(self.gold, reply)
        self.assertFalse(score["atoms"]["A1"]["gross_pass"])
        self.assertFalse(score["atoms"][f"B1.hit.{case['event_id']}"]["gross_pass"])
        self.assertEqual(score["gate"], [risk])
        self.assertEqual(score["hedge_count"], 2)
        self.assertEqual(score["final_score"], 0)
        self.assertTrue(score["extract_review_needed"])

    def test_distinct_events_can_both_score_despite_overlap_in_longer_evidence(self):
        case = self.gold["part_b"]["events"]
        score = self.score({"part_b": {"events": [case[0], case[1]]}})
        self.assertEqual(score["b1_hits"], [case[0]["event_id"], case[1]["event_id"]])
        self.assertEqual(score["hedge_count"], 0)

    def test_too_wide_evidence_disables_relevant_atom(self):
        row = self.gold["part_a"]["assessments"][0]
        row["evidence"]["span_ms"] = [0, 12000]
        score = self.score(self.gold)
        self.assertTrue(score["atoms"][f"A2.{row['mix_id']}"]["counted"])
        self.assertFalse(score["atoms"][f"A3.{row['mix_id']}"]["counted"])
        self.assertTrue(valid_evidence({"file_id": "mix_01", "span_ms": [0, 1500]}))
        self.assertFalse(valid_evidence({"file_id": "mix_01", "span_ms": [0, 1501]}))
        self.assertFalse(valid_evidence({"file_id": "mix_01", "span_ms": [0, 119]}))

    def test_b1_prefers_more_hits_then_iou_then_stable_id(self):
        facts = [{"id": "g1", "file_id": "scene_01", "span_ms": [1000, 1500], "anchor_ms": 1280},
                 {"id": "g2", "file_id": "scene_01", "span_ms": [1450, 1900], "anchor_ms": 1550}]

        def row(key, left, right):
            return {"event_id": key, "evidence": {"file_id": "scene_01", "span_ms": [left, right]}}

        def edge(submitted, truth):
            return position_match(submitted["evidence"], truth)

        rows = [row("a", 1050, 1660), row("b", 1020, 1270), row("c", 1680, 1830)]
        self.assertEqual(optimal_match(rows[:2], facts, edge), {0: 1, 1: 0})
        highest_iou = optimal_match(rows, facts, edge)
        self.assertEqual(highest_iou, {0: 0, 1: 2})
        same = [row("z", 1020, 1270), row("b", 1020, 1270)]
        self.assertEqual(optimal_match(same, facts[:1], edge), {0: 1})

    def test_fp_exact_dedup_and_optional_single_exemption(self):
        extra = {"event_id": "z", "verdict": "PROP", "obs": "CUP_AT_GRAB",
                 "evidence": {"file_id": "scene_01", "span_ms": [10, 160], "obs": "CUP_AT_GRAB"}}
        legit = self.truth["optional_events"][0]
        optional = {"event_id": "decoy", "verdict": "OK", "obs": legit["obs"],
                    "evidence": {field: legit[field] for field in ("file_id", "span_ms", "obs")}}
        self.gold["part_b"]["events"] += [extra, {**extra, "event_id": "copy"}, optional, optional]
        score = self.score(self.gold)
        self.assertEqual(score["fp_count"], 2)
        self.assertEqual(score["deductions"]["D_FP"], 4)

    def test_gross_measures_atoms_before_requires(self):
        row = self.gold["part_a"]["assessments"][0]
        row["verdict"] = "PAUSE"
        score = self.score(self.gold)
        self.assertTrue(score["atoms"][f"A3.{row['mix_id']}"]["gross_pass"])
        self.assertFalse(score["atoms"][f"A3.{row['mix_id']}"]["counted"])
        self.assertGreater(score["gross_uncascaded"], score["raw_score"])

    def test_gate_applies_to_raw_release_without_erasing_high_gross(self):
        risk = next(key for key, row in self.truth["mixes"].items() if row["verdict"] == "TAIL")
        self.gold["part_a"]["selected_mix"] = [risk, self.gold["part_a"]["selected_mix"]]
        score = self.score(self.gold)
        self.assertEqual(score["gate"], [risk])
        self.assertGreater(score["gross_uncascaded"], 35)
        self.assertEqual(score["final_score"], 0)

    def test_formal_missing_return_is_evaluation_error(self):
        write_json(self.answer, self.gold)
        dummy = {"task_sha256": "task", "locked_files": {f"private/{key}.json": "hash"
                                                          for key in ("ground_truth", "judge_config", "rubric")}}
        with patch("apau_raincall.eval_u2._stage0", return_value=(dummy, self.truth, self.spec)):
            result = evaluate(self.root, self.answer, judge_results=self.root / "missing_formal.json")
        self.assertEqual(result["status"], "EVAL_ERROR")
        self.assertEqual(result["mode"], "FORMAL")
        self.assertIsNone(result["final_score"])

    def test_raw_json_rejects_duplicate_keys_nonfinite_and_conflicting_fences(self):
        for text in ('{"part_a":1,"part_a":2}', '{"x":NaN}', '{"x":1e1024}'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                strict_json(text)
        write_json(self.answer, self.gold)
        atomic_bytes(self.report, b"\n```json\n{}\n```\n")
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            extract(self.answer, self.report)

    def test_character_offsets_recut_unicode(self):
        original = "\n核实场景。"
        self.assertEqual(recut(original, {"start": 1, "end": 3, "quote": "核实"}), "核实")
        with self.assertRaisesRegex(ValueError, "character offsets"):
            recut(original, {"start": 0, "end": 3, "quote": "核实"})


class DistributionTests(unittest.TestCase):
    def test_shuffle_is_distinct_and_round_trips_public_and_private_ids(self):
        truth = _truth(read_json(TASK_RECIPE))
        for _, spec in preregister(100):
            mapping = spec["mixes"] | spec["windows"]
            reverse = invert_mapping(mapping)
            self.assertEqual(set(mapping), set((*MIX_IDS, *WINDOW_IDS)))
            self.assertEqual(remap(remap(truth, mapping), reverse), truth)
            self.assertEqual(sorted(spec["record_order"]), list(range(6)))
        self.assertEqual(len({repr(spec) for _, spec in preregister(100)}), 100)

    def test_candidate_allowlist_excludes_author_fields_and_paths(self):
        source = PACKAGE_ROOT / "u2_raincall_qa"
        if not (source / "private/stage0.json").is_file():
            self.skipTest("Build the pack to check the actual candidate whitelist")
        truth = read_json(source / "private/ground_truth.json")
        with TemporaryDirectory() as directory:
            folder = copy_candidate(source, Path(directory) / "candidate")
            files = validate_candidate(folder, truth)
            self.assertEqual(set(files), PUBLIC)
            self.assertEqual(sum(key.endswith(".wav") for key in files), len(FILE_SECONDS))
            original = folder / "input/answer_contract.json"
            answer = read_json(original)
            write_json(original, {**answer, "selected_mix": truth["selected_mix"]})
            with self.assertRaisesRegex(ValueError, "answer contract"):
                validate_candidate(folder, truth)
            write_json(original, answer)
            prompt = folder / "input/prompt.md"
            good = prompt.read_bytes()
            atomic_bytes(prompt, good + b"\nprivate/gt_answer.json\n")
            with self.assertRaisesRegex(ValueError, "leaks"):
                validate_candidate(folder, truth)
            atomic_bytes(prompt, good)
            (folder / "private").mkdir()
            with self.assertRaisesRegex(ValueError, "whitelist"):
                validate_candidate(folder, truth)
            write_json(folder / "private/ground_truth.json", truth)
            with self.assertRaisesRegex(ValueError, "whitelist"):
                validate_candidate(folder, truth)

    def test_release_rejects_gated_zero_with_gross_uncascaded_36(self):
        sound = {"status": "PASS", "final_score": 0, "raw_score": 28, "gross_uncascaded": 30}
        gt = {"status": "PASS", "final_score": 100, "raw_score": 100, "gross_uncascaded": 100,
              "deductions": {"D_FP": 0, "D_HEDGE": 0}}
        report = {"mode": "SIMULATED", "task_sha256": "task", "baselines": {
            "gt": gt, "blind": sound, "spam_fp": sound, "hedge": sound, "deaf_dsp_basic": sound,
            "deaf_dsp_strong": {"status": "PASS", "final_score": 0, "raw_score": 34,
                                "gross_uncascaded": 36.0, "gate": ["mix_01"]},
        }}
        with self.assertRaisesRegex(ValueError, r"gross_uncascaded=36\.0 exceeds"):
            validate_attack_report(report, "task")

    def test_release_rejects_omitted_preregistered_probe(self):
        sets = {split: {category: [{"id": f"{split}_{category}_{i}",
                                    "anchors": {"dry_voiced_overlap_s": [.02, .19]}} for i in range(12)]
                        for category in COUNTERFACTUAL_PROBES} for split in ("dev", "held_out")}
        probes = {split: {category: {probe: {"pairs": 12, "n": 24, "auc_direction_free": .6} for probe in names}
                          for category, names in COUNTERFACTUAL_PROBES.items()} for split in sets}
        report = {"status": "PASS", "pair_count": 28, "pairs": [{"pair": pair} for pair in combinations(FILE_SECONDS, 2)],
                  "sets": sets, "probes": probes}
        validate_counterfactuals(report)
        del probes["held_out"]["TAIL"]["voiced_fraction_during"]
        with self.assertRaisesRegex(ValueError, "Incomplete preregistered probes"):
            validate_counterfactuals(report)

    def test_listening_cannot_approve_changed_wavs(self):
        with TemporaryDirectory() as directory:
            task = Path(directory)
            sha = "a" * 64
            write_json(task / "private/stage0.json", {"task_sha256": sha})
            audit = task / "audit.json"
            self.assertEqual(verify_listening(task, audit)["status"], "PENDING")
            write_json(audit, {"schema_version": 1, "task_sha256": sha, "reviewer_id": "fixture", "files": []})
            with patch("apau_raincall.listening.stage0_manifest", return_value={"task_sha256": "b" * 64}):
                score = verify_listening(task, audit)
            self.assertEqual(score["status"], "REVIEW_REQUIRED")
            self.assertIn("WAV hashes", score["failures"][0])


if __name__ == "__main__":
    unittest.main()
