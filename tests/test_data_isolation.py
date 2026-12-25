"""Small, offline VQA construction and manifest regression tests."""
from __future__ import annotations

import copy
import hashlib
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import yaml
from PIL import Image

from src.data import (check_splits, build_flir_vqa_samples, build_nyu_vqa_samples,
                      encode_depth_pseudo_normal_rgb, encode_thermal_intensity_rgb,
                      validate_data_config, verify_split_manifest)


def images(index):
    rng = np.random.default_rng(index)
    return (Image.fromarray(rng.integers(0, 256, size=(8, 8, 3), dtype=np.uint8)),
            Image.fromarray(rng.integers(0, 256, size=(8, 8), dtype=np.uint8)))


def thermal(index, group):
    rgb, ir = images(index)
    row = dict(rgb=rgb, ir=ir, image_caption=f"Location token_{index:04d} target_{index:04d}.")
    if group is not None:
        row["sequence_id"] = group
    return row


def depth(index, group):
    image, aux = images(index)
    return dict(image=image, depth=aux, label=np.full((8, 8), 4, dtype=np.uint8), scene_id=group)


def fixture(**splits):
    def load(name, *, split, streaming=False):
        assert not streaming and name == "fixture"
        return iter(splits[split])
    return patch.dict(sys.modules, {"datasets": SimpleNamespace(load_dataset=load)})


class DataIsolationTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1] / "configs" / "nyu_flir_2b.yaml"
        self.config = yaml.safe_load(path.read_text(encoding="utf-8"))["data"]
        self.config["image_size"] = [8, 8]
        self.rows = [thermal(i, i % 2) for i in range(8)]

    def flir(self, rows=None, seed=42):
        with fixture(train=self.rows if rows is None else rows):
            return build_flir_vqa_samples("fixture", 4, 4, seed, config=self.config)

    def test_interleaved_sequences_and_candidate_pools_are_disjoint(self):
        train, test = self.flir()
        self.assertTrue({it["group_id"] for it in train}.isdisjoint(it["group_id"] for it in test))
        self.assertTrue({c for it in train for c in it["choices"]}.isdisjoint(
            c for it in test for c in it["choices"]))
        for split in (train, test):
            for sample in split:
                self.assertEqual(set(sample["choice_source_ids"]), {it["sample_id"] for it in split})
                self.assertEqual(sample["choices"][sample["answer_idx"]], sample["true_label_str"])
        manifest = check_splits(train, test, require_groups=True)
        self.assertEqual(manifest["counts"], {"train": 4, "test": 4})
        self.assertEqual(manifest, verify_split_manifest(json.loads(json.dumps(manifest)), require_groups=True))
        self.assertEqual(manifest, check_splits(*self.flir()))
        self.assertEqual([it["sample_id"] for it in train], [it["sample_id"] for it in self.flir(seed=5)[0]])
        self.assertNotIn("Location", json.dumps(manifest))

    def test_large_scale_synthetic_captions_have_zero_cross_split_occurrences(self):
        # Repeat the selection protocol with unique tiny sensor inputs and the
        # same 304 text labels as the initial contamination reproduction.
        rows = [dict(thermal(i, None), image_caption=f"Scene reference_{i:04d}") for i in range(304)]
        with fixture(train=rows):
            train, test = build_flir_vqa_samples("fixture", 160, 64, 42, config=self.config)
        positives = {row["true_label_str"] for row in test}
        self.assertEqual(len(positives), 64)
        self.assertEqual(sum(label in positives for row in train for label in row["choices"]), 0)

    def test_unchanged_sensor_encodings_match_pre_refactor_reference(self):
        _, image = images(4)
        shape = (17, 23)
        raw = np.asarray(image.resize(shape), dtype=np.float32)
        def original_plane(low, high):
            a, b = float(np.percentile(raw, low)), float(np.percentile(raw, high))
            return np.clip((raw - a) / max(b - a, 1e-5), 0.0, 1.0)
        depth = original_plane(2, 98)
        gy, gx = np.gradient(depth)
        expected = np.stack([depth, np.clip(0.5 + 3.0 * gx, 0, 1),
                             np.clip(0.5 + 3.0 * gy, 0, 1)], axis=-1)
        np.testing.assert_array_equal(encode_depth_pseudo_normal_rgb(image, shape), expected)
        np.testing.assert_array_equal(encode_thermal_intensity_rgb(image, shape),
                                      np.repeat(original_plane(1, 99)[..., None], 3, axis=-1))

    def test_images_quantized_to_the_same_encoder_input_are_duplicates(self):
        rows = [thermal(i, i // 4) for i in range(8)]
        plane = (np.arange(64).reshape(8, 8) * 1000).astype(np.uint16)
        rows[0]["ir"] = Image.fromarray(plane.copy())
        plane[3, 4] += 1
        rows[4]["ir"] = Image.fromarray(plane)
        with self.assertRaises(ValueError):
            self.flir(rows)

    def test_secondary_acquisition_id_cannot_cross_splits(self):
        rows = [dict(thermal(i, i), video_id="shared") for i in range(8)]
        with self.assertRaises(ValueError):
            self.flir(rows)
        for i, row in enumerate(rows):
            row["video_id"] = f"recording-{i % 2}"
        train, test = self.flir(rows)
        doc = check_splits(train, test, require_groups=True)
        self.assertTrue(doc["group_verified"])
        source = doc["samples"][0]["group_ids"]["video_id"]
        doc["samples"][-1]["group_ids"]["video_id"] = source
        self.reject_even_with_rehashed_records(doc)

    def test_incomplete_grouping_is_marked_diagnostic(self):
        rows = [thermal(i, None) for i in range(8)]
        for replace in (False, True):
            if replace:
                rows[0]["scene_id"] = "A"
            split = self.flir(rows)
            metadata = check_splits(*split)
            self.assertFalse(metadata["group_verified"])
            with self.assertRaises(ValueError):
                check_splits(*split, require_groups=True)
            with self.assertRaises(ValueError):
                verify_split_manifest(metadata, require_groups=True)

    def test_duplicate_or_missing_examples_cannot_fulfil_requested_count(self):
        with self.assertRaises(ValueError):
            self.flir([])
        with self.assertRaises(ValueError):
            self.flir([thermal(i, 0) for i in range(10)])
        for field, value in (("image_caption", None), ("image_caption", " "),
                             ("image_caption", "LOCATION   token_0001   TARGET_0001!"),
                             ("rgb", self.rows[1]["rgb"].copy()), ("ir", self.rows[1]["ir"].copy())):
            with self.subTest(field=field):
                rows = [dict(self.rows[0], **{field: value})] + self.rows[1:]
                with self.assertRaises(ValueError):
                    self.flir(rows)
        # Verify duplicate captions are cleanly skipped when sufficient unique rows follow (no key shadowing)
        extra_with_dups = [
            self.rows[0],
            dict(thermal(99, 0), image_caption="LOCATION   token_0000   TARGET_0000!"),
            *self.rows[1:],
        ]
        tr_dedup, te_dedup = self.flir(extra_with_dups)
        self.assertEqual((len(tr_dedup), len(te_dedup)), (4, 4))

    def test_manifest_cannot_mix_candidates_groups_or_owners(self):
        doc = check_splits(*self.flir())
        for field, value in (("group_id", doc["samples"][4]["group_id"]),
                             ("answer_idx", -1), ("question_sha256", "bad"),
                             ("rgb_sha256", doc["samples"][4]["rgb_sha256"])):
            forged = copy.deepcopy(doc)
            forged["samples"][0][field] = value
            self.reject_even_with_rehashed_records(forged)
        forged = copy.deepcopy(doc)
        sample = forged["samples"][0]
        wrong = (sample["answer_idx"] + 2) % 4
        sample["choice_source_ids"][wrong] = doc["samples"][4]["sample_id"]
        sample["choice_sha256"][wrong] = doc["samples"][4]["true_sha256"]
        self.reject_even_with_rehashed_records(forged)
        for field, value in (("counts", {"train": 1, "test": 1}), ("group_verified", False),
                             ("split_sha256", ""), ("samples", [])):
            with self.assertRaises(ValueError):
                verify_split_manifest(dict(doc, **{field: value}))

    def reject_even_with_rehashed_records(self, forged):
        payload = json.dumps(forged["samples"], sort_keys=True, separators=(",", ":"))
        forged["split_sha256"] = hashlib.sha256(payload.encode()).hexdigest()
        with self.assertRaises(ValueError):
            verify_split_manifest(forged)

    def test_nyu_official_split_uses_absent_vocabulary_and_respects_groups(self):
        train = [dict(depth(0, "train"), label=np.zeros((8, 8))), depth(1, "train")]
        test = [depth(1, "test"), depth(2, "train"), depth(3, "test")]
        with fixture(train=train, test=test):
            left, right = build_nyu_vqa_samples("fixture", 1, 1, 8, config=self.config)
        manifest = check_splits(left, right, require_groups=True)
        self.assertEqual(verify_split_manifest(manifest), manifest)
        for it in left + right:
            self.assertEqual(it["choices"][it["answer_idx"]], "bed")
            self.assertTrue(all(k.startswith("nyu:") for k in it["choice_source_ids"]))
        with fixture(train=train, test=test[:2]), self.assertRaises(ValueError):
            build_nyu_vqa_samples("fixture", 1, 1, 8, config=self.config)

    def test_bad_transform_parameters_and_tampered_question_rejected(self):
        for field, value in (("thermal_percentiles", [90, 12]), ("image_size", [0, 8]),
                             ("depth_gradient_gain", float("nan")), ("group_fields", [])):
            with self.assertRaises(ValueError):
                validate_data_config(dict(self.config, **{field: value}))
        train, test = self.flir()
        train[0]["question"] = test[0]["question"]
        with self.assertRaises(ValueError):
            check_splits(train, test)

    def test_flir_excessive_keyword_overlap_fails_closed(self):
        high_overlap = [
            dict(thermal(i, i % 2), image_caption=f"Street scene {i} has a parked vehicle.")
            for i in range(8)
        ]
        with self.assertRaises(ValueError):
            self.flir(high_overlap)
        natural_low_overlap = [
            dict(thermal(0, 0), image_caption="cars are driving down the highway with a sign on the side"),
            dict(thermal(1, 0), image_caption="people are standing on a pier with a building in the background"),
            dict(thermal(2, 0), image_caption="there is a man riding a skateboard down the street"),
            dict(thermal(3, 0), image_caption="there is a woman walking a dog near the park trees"),
            dict(thermal(4, 1), image_caption="bicycles are locked outside a brick storefront at dusk"),
            dict(thermal(5, 1), image_caption="a bus is waiting at an intersection under traffic lights"),
            dict(thermal(6, 1), image_caption="pedestrians cross a plaza beside a fountain at night"),
            dict(thermal(7, 1), image_caption="a motorcycle turns onto a bridge over calm water"),
        ]
        nat_train, nat_test = self.flir(natural_low_overlap)
        self.assertEqual((len(nat_train), len(nat_test)), (4, 4))
        train, test = self.flir()
        manifest = check_splits(train, test, max_keyword_overlap=self.config["max_keyword_overlap"])
        self.assertEqual(
            verify_split_manifest(manifest, max_keyword_overlap=self.config["max_keyword_overlap"]),
            manifest,
        )
        with self.assertRaises(ValueError):
            verify_split_manifest(manifest, max_keyword_overlap=0)

    def test_octosense_metric_depth_valid_only_pooling_and_caption_sanitization(self):
        from src.config import load_octosense_config
        from src.data.octosense_trimodal import (
            pool_sparse_metric_depth_to_pseudo_normal_rgb,
            sanitize_octosense_static_caption,
        )

        # 1. Valid-only minimum-positive pooling never averages 0-holes into foreground depth
        sparse = np.zeros((32, 32), dtype=np.uint16)
        sparse[2::4, 2::4] = 1800  # 1/16 valid coverage uniformly across 8x8 blocks (18.0 m background)
        sparse[8:16, 8:16] = 0
        sparse[10, 10] = 250  # single close obstacle return (2.5 m) inside otherwise empty 4x4 block
        cfg_small = dict(self.config, image_size=[8, 8])
        pseudo = pool_sparse_metric_depth_to_pseudo_normal_rgb(
            sparse, config=cfg_small, min_valid_fraction=0.04
        )
        self.assertEqual(pseudo.shape, (8, 8, 3))
        self.assertTrue(np.isfinite(pseudo).all())
        self.assertGreaterEqual(float(pseudo.min()), 0.0)
        self.assertLessEqual(float(pseudo.max()), 1.0)
        # Foreground obstacle block (2, 2) has strictly lower normalized depth channel than background (0, 0)
        self.assertLess(float(pseudo[2, 2, 0]), float(pseudo[0, 0, 0]) - 0.5)

        # Below min_valid_fraction must fail closed
        too_sparse = np.zeros((32, 32), dtype=np.uint16)
        too_sparse[0, 0] = 500
        with self.assertRaises(ValueError):
            pool_sparse_metric_depth_to_pseudo_normal_rgb(too_sparse, config=cfg_small, min_valid_fraction=0.05)

        # 2. Temporal ego-motion clauses are stripped while static multi-sensor scene semantics remain intact
        raw_cap = (
            "The ego vehicle is driving straight at 11.4 m/s (decelerating) for 5.0 seconds. "
            "An urban avenue features parked sedans, brick storefronts, and pedestrians waiting near a crosswalk."
        )
        clean_cap = sanitize_octosense_static_caption(raw_cap)
        self.assertNotIn("m/s", clean_cap)
        self.assertNotIn("decelerating", clean_cap.lower())
        self.assertNotIn("5.0 seconds", clean_cap.lower())
        self.assertIn("parked sedans", clean_cap)
        self.assertIn("crosswalk", clean_cap)
        # Pure ego-motion captions must return empty string rather than falling back to ego-motion text
        ego_only = "The ego vehicle is driving straight at 11.4 m/s. Ego car turns left for 5.0 seconds."
        self.assertEqual(sanitize_octosense_static_caption(ego_only), "")
        self.assertEqual(load_octosense_config()["octosense_benchmark"]["platform"], "car")

        # 3. 2D Euclidean Voronoi hole fill propagates spatially nearest valid depth
        from src.data.octosense_trimodal import _cosine_sim, fill_holes_nearest_spatial_valid_2d

        plane_val = np.zeros((3, 9), dtype=np.float32)
        plane_mask = np.zeros((3, 9), dtype=bool)
        plane_val[1, 1] = 250.0   # small near foreground pole at col 1
        plane_mask[1, 1] = True
        plane_val[1, 6] = 1800.0  # far background wall at col 6
        plane_mask[1, 6] = True
        filled = fill_holes_nearest_spatial_valid_2d(plane_val, plane_mask)
        # Holes closer to col 1 receive 250.0; holes closer to col 6 receive 1800.0 (NOT flooded by 250.0!)
        for c_near in (0, 1, 2, 3):
            self.assertEqual(float(filled[1, c_near]), 250.0)
        for c_far in (4, 5, 6, 7, 8):
            self.assertEqual(float(filled[1, c_far]), 1800.0)
        # Exact tie on 1x5 with valid at cols 1 and 3: col 2 ties (d^2=1 vs 1) and picks smaller col 1 deterministically
        tie_filled = fill_holes_nearest_spatial_valid_2d(
            np.array([[0.0, 900.0, 0.0, 300.0, 0.0]], dtype=np.float32),
            np.array([[False, True, False, True, False]]),
        )
        self.assertEqual(float(tie_filled[0, 2]), 900.0)
        self.assertEqual(float(tie_filled[0, 4]), 300.0)

        # 4. _cosine_sim fails closed on NaN, Inf, zero-norm, or mismatched vectors
        good_v = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        self.assertAlmostEqual(_cosine_sim(good_v, good_v), 1.0, places=6)
        for bad_v in (
            np.array([np.nan, 1.0, 0.0], dtype=np.float32),
            np.array([np.inf, 1.0, 0.0], dtype=np.float32),
            np.zeros(3, dtype=np.float32),
            np.ones(4, dtype=np.float32),
            np.ones((1, 3), dtype=np.float32),
        ):
            with self.assertRaises(ValueError):
                _cosine_sim(good_v, bad_v)

    def test_octosense_rectification_and_pps_main_clock_timestamp_sync(self):
        from tempfile import TemporaryDirectory
        from src.config import load_octosense_config
        from src.data.octosense_trimodal import (
            _stereo_rectify_left_bouguet_np,
            compute_left_stereo_rectification,
            extract_octosense_bag_windows_from_handles,
            rectify_pinhole_radtan_rgb_np,
        )

        # 1. Left-RGB stereo rectification + radial-tangential undistortion restores pinhole geometry
        w, h = 64, 48
        K_l = np.array([[42.0, 0.0, 31.5], [0.0, 42.0, 23.5], [0.0, 0.0, 1.0]], dtype=np.float64)
        D_l = np.array([-0.18, 0.06, 0.001, -0.001], dtype=np.float64)
        K_r = np.array([[42.2, 0.0, 31.2], [0.0, 42.2, 23.6], [0.0, 0.0, 1.0]], dtype=np.float64)
        D_r = np.array([-0.17, 0.05, -0.001, 0.001], dtype=np.float64)
        T_lr = np.eye(4, dtype=np.float64)
        T_lr[0, 3] = 0.20  # 20 cm baseline (left camera in right camera or vice-versa)
        R_rect, K_rect = compute_left_stereo_rectification(K_l, D_l, K_r, D_r, T_lr, (w, h), alpha=0.0)
        T_rl = np.linalg.inv(T_lr)
        R_np, K_np = _stereo_rectify_left_bouguet_np(K_l, D_l, K_r, D_r, T_rl[:3, :3], T_rl[:3, 3:4], (w, h), alpha=0.0)
        np.testing.assert_allclose(R_rect, R_np, atol=1e-10)
        np.testing.assert_allclose(K_rect, K_np, atol=1e-2)

        # Synthesize a distorted raw frame from a known rectified target plane and verify inverse recovery
        uu, vv = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
        target_rect = np.stack(
            [
                np.clip(255.0 * (uu / (w - 1.0)), 0, 255),
                np.clip(255.0 * (vv / (h - 1.0)), 0, 255),
                np.full((h, w), 128.0),
            ],
            axis=-1,
        ).astype(np.uint8)
        rect_self = rectify_pinhole_radtan_rgb_np(
            target_rect,
            K_raw=K_rect,
            dist_coeffs=np.zeros(4, dtype=np.float64),
            R_rect=np.eye(3, dtype=np.float64),
            K_rect=K_rect,
        )
        np.testing.assert_allclose(rect_self.astype(np.float32), target_rect.astype(np.float32), atol=1.0)
        rect_distorted = rectify_pinhole_radtan_rgb_np(
            target_rect, K_raw=K_l, dist_coeffs=D_l, R_rect=R_rect, K_rect=K_rect
        )
        self.assertFalse(np.array_equal(rect_distorted, target_rect))

        # 2. PPS main-clock `img/left/t` & `infrared/t` nearest-timestamp pairing with IR offset + dropout gap
        octo_full_cfg = load_octosense_config()
        data_cfg = dict(octo_full_cfg["data"], image_size=[8, 8])
        octo_cfg = dict(octo_full_cfg["octosense_benchmark"], max_frames_per_bag=4, min_window_spacing_sec=4.0)

        rgb_t = np.arange(400, dtype=np.float64) * 0.10  # 10 Hz: 0.0 .. 39.9 s
        # Non-uniform IR timestamps with +0.85 s delayed start and a 4.0 s mid-stream sensor stall around t=10.0 s!
        # Naive index scaling round(rgb_idx * N_ir / N_rgb) would pick completely wrong frames (> 1.5 s error).
        ir_part1 = np.arange(0.85, 8.85, 0.02, dtype=np.float64)   # covers t in [0.85, 8.83]
        ir_part2 = np.arange(13.00, 39.90, 0.022, dtype=np.float64)  # gap (8.83, 13.00) -> t=10.0 s MUST be skipped!
        ir_t = np.concatenate([ir_part1, ir_part2])

        scan_ts = np.array([2.004, 10.003, 18.006, 26.005], dtype=np.float64)
        ouster_t = np.array([1.001, 2.004, 6.002, 10.003, 14.001, 18.006, 22.003, 26.005], dtype=np.float64)
        lidar_indices = np.array([1, 3, 5, 7], dtype=np.int64)
        left_indices = np.array([20, 100, 180, 260], dtype=np.int64)
        depth_stack = np.full((4, h, w), 950, dtype=np.uint16)
        for k in range(4):
            depth_stack[k, 8:24, 8:24] = 300 + 40 * k

        meta_dtype = np.dtype([("timestamp", "<f8")])
        win_meta = np.array([(2.0,), (10.0,), (18.0,), (26.0,)], dtype=meta_dtype)
        raw_caps = np.array(
            [
                b"The ego vehicle moves at 8.0 m/s. Brick townhouses line a cobblestone lane beside parked bicycles.",
                b"Pedestrians cross near a granite fountain outside a glass railway station.",
                b"Cargo trucks wait beside stacked timber pallets inside a harbour depot.",
                b"Motorcycles park beneath striped awnings opposite a neighbourhood bakery.",
            ]
        )
        embs = np.eye(4, 8, dtype=np.float32)

        def _decode_rgb(targets):
            return {
                idx: np.full((h, w, 3), 20 + (idx % 200), dtype=np.uint8) for idx in targets
            }, int(rgb_t.size)

        def _decode_ir(targets):
            return {
                idx: np.full((h, w, 3), 30 + (idx % 200), dtype=np.uint8) for idx in targets
            }, int(ir_t.size)

        try:
            import h5py
        except ImportError:
            h5py = None

        with TemporaryDirectory() as tmp:
            if h5py is not None:
                cap_p, gt_p, dat_p = Path(tmp) / "captions.h5", Path(tmp) / "gt.h5", Path(tmp) / "data.h5"
                with h5py.File(cap_p, "w") as f_c:
                    f_c.create_dataset("captions", data=raw_caps)
                    f_c.create_dataset("embeddings", data=embs)
                    f_c.create_dataset("metadata", data=win_meta)
                with h5py.File(gt_p, "w") as f_g:
                    f_g.create_dataset("timestamps", data=scan_ts)
                    f_g.create_dataset("lidar_indices", data=lidar_indices)
                    f_g.create_dataset("left_img_indices", data=left_indices)
                    f_g.create_dataset("raw_res", data=np.array([w, h], dtype=np.int32))
                    f_g.create_dataset("depth_cm", data=depth_stack)
                    f_g.create_dataset("K_rect", data=K_rect)
                    f_g.create_dataset("R3", data=R_rect)
                with h5py.File(dat_p, "w") as f_d:
                    f_d.create_dataset("ouster/t", data=ouster_t)
                    f_d.create_dataset("img/left/t", data=rgb_t)
                    f_d.create_dataset("img/left/intrinsics", data=K_l)
                    f_d.create_dataset("img/left/dist_coeffs", data=D_l)
                    f_d.create_dataset("img/left/resolution", data=np.array([w, h], dtype=np.int64))
                    f_d.create_dataset("img/right/intrinsics", data=K_r)
                    f_d.create_dataset("img/right/dist_coeffs", data=D_r)
                    f_d.create_dataset("calib/imgl_T_imgr", data=T_lr)
                    f_d.create_dataset("infrared/t", data=ir_t)
                f_cap, f_gt, f_dat = h5py.File(cap_p, "r"), h5py.File(gt_p, "r"), h5py.File(dat_p, "r")
            else:
                f_cap = {"captions": raw_caps, "embeddings": embs, "metadata": win_meta}
                f_gt = {
                    "timestamps": scan_ts,
                    "lidar_indices": lidar_indices,
                    "left_img_indices": left_indices,
                    "raw_res": np.array([w, h], dtype=np.int32),
                    "depth_cm": depth_stack,
                    "K_rect": K_rect,
                    "R3": R_rect,
                }
                f_dat = {
                    "ouster/t": ouster_t,
                    "img/left/t": rgb_t,
                    "img/left/intrinsics": K_l,
                    "img/left/dist_coeffs": D_l,
                    "img/left/resolution": np.array([w, h], dtype=np.int64),
                    "img/right/intrinsics": K_r,
                    "img/right/dist_coeffs": D_r,
                    "calib/imgl_T_imgr": T_lr,
                    "infrared/t": ir_t,
                }
            # Plain string data_source="official_hf_octosense" without verified provenance capability MUST fail closed
            import types
            from unittest.mock import patch as mock_patch
            from src.data.octosense_trimodal import (
                _VerifiedOctoSenseProvenance,
                _VerifiedOfficialFrameSource,
                load_and_verify_octosense_metadata,
                partition_stage_train_bags_for_external_calibration,
            )

            with self.assertRaises(PermissionError):
                _VerifiedOctoSenseProvenance(object(), {}, {})

            meta_row_sync = {
                "bag_id": "car/sess10/bag_sync_test",
                "platform": "car",
                "session": "sess10",
                "split": "train",
                "has_seg": True,
                "is_daytime": True,
                "duration_s": 60.0,
                "rgb_cal_id": "cam_cal_test_01",
                "sensor_dropout": "nan",
            }

            def _mock_hf_download(*, repo_id, repo_type, filename, revision, local_dir):
                target = Path(local_dir) / filename
                if filename == "metadata.jsonl":
                    target.write_text(json.dumps(meta_row_sync) + "\n", encoding="utf-8")
                else:
                    target.write_bytes(b"PAR1_FAKE_PARQUET_BYTES_SYNC_TEST")
                return str(target)

            fake_hf = types.ModuleType("huggingface_hub")
            fake_hf.hf_hub_download = _mock_hf_download
            fake_pa = types.ModuleType("pyarrow")
            fake_pq = types.ModuleType("pyarrow.parquet")
            fake_pq.read_table = lambda _p, columns=None: types.SimpleNamespace(to_pylist=lambda: [dict(meta_row_sync)])
            fake_pa.parquet = fake_pq

            # Missing pyarrow MUST fail closed
            with mock_patch.dict("sys.modules", {"pyarrow": None, "pyarrow.parquet": None}):
                with self.assertRaisesRegex(RuntimeError, "requires pyarrow"):
                    load_and_verify_octosense_metadata("anthonytec2/OctoSense", "a" * 40, target_platform="car")

            # Parquet vs JSONL scalar or sensor_dropout mismatch MUST fail closed
            bad_pq = types.ModuleType("pyarrow.parquet")
            bad_pq.read_table = lambda _p, columns=None: types.SimpleNamespace(
                to_pylist=lambda: [{**meta_row_sync, "rgb_cal_id": "tampered_cal"}]
            )
            bad_pa = types.ModuleType("pyarrow")
            bad_pa.parquet = bad_pq
            with mock_patch.dict("sys.modules", {"huggingface_hub": fake_hf, "pyarrow": bad_pa, "pyarrow.parquet": bad_pq}):
                with self.assertRaisesRegex(ValueError, "mismatch"):
                    load_and_verify_octosense_metadata("anthonytec2/OctoSense", "a" * 40, target_platform="car")

            bad_drop_pq = types.ModuleType("pyarrow.parquet")
            bad_drop_pq.read_table = lambda _p, columns=None: types.SimpleNamespace(
                to_pylist=lambda: [{**meta_row_sync, "sensor_dropout": "infrared"}]
            )
            bad_drop_pa = types.ModuleType("pyarrow")
            bad_drop_pa.parquet = bad_drop_pq
            with mock_patch.dict(
                "sys.modules", {"huggingface_hub": fake_hf, "pyarrow": bad_drop_pa, "pyarrow.parquet": bad_drop_pq}
            ):
                with self.assertRaisesRegex(ValueError, "sensor_dropout"):
                    load_and_verify_octosense_metadata("anthonytec2/OctoSense", "a" * 40, target_platform="car")

            with mock_patch.dict("sys.modules", {"huggingface_hub": fake_hf, "pyarrow": fake_pa, "pyarrow.parquet": fake_pq}):
                _, verified_sync_prov = load_and_verify_octosense_metadata(
                    "anthonytec2/OctoSense", "a" * 40, target_platform="car"
                )
            self.assertIsInstance(verified_sync_prov, _VerifiedOctoSenseProvenance)
            self.assertTrue(verified_sync_prov.payload["parquet_scalar_schema_verified"])
            self.assertEqual(len(verified_sync_prov.payload["metadata_parquet_sha256"]), 64)

            try:
                with self.assertRaisesRegex(ValueError, "_VerifiedOctoSenseProvenance"):
                    extract_octosense_bag_windows_from_handles(
                        bag_id="car/sess10/bag_sync_test",
                        captions_h5=f_cap,
                        gt_h5=f_gt,
                        data_h5=f_dat,
                        decode_rgb_fn=_decode_rgb,
                        decode_ir_fn=_decode_ir,
                        need_depth=True,
                        need_thermal=True,
                        data_cfg=data_cfg,
                        octo_cfg=octo_cfg,
                        rgb_cal_id="cam_cal_test_01",
                        data_source="official_hf_octosense",
                    )
                extracted = extract_octosense_bag_windows_from_handles(
                    bag_id="car/sess10/bag_sync_test",
                    captions_h5=f_cap,
                    gt_h5=f_gt,
                    data_h5=f_dat,
                    decode_rgb_fn=_decode_rgb,
                    decode_ir_fn=_decode_ir,
                    need_depth=True,
                    need_thermal=True,
                    data_cfg=data_cfg,
                    octo_cfg=octo_cfg,
                    rgb_cal_id="cam_cal_test_01",
                    official_provenance=verified_sync_prov,
                )
            finally:
                if h5py is not None:
                    f_cap.close()
                    f_gt.close()
                    f_dat.close()

        # Window at t=10.0s fell inside the IR dropout gap (8.83..13.00s) and MUST be skipped; 3 windows survive!
        self.assertEqual([it["rgb_frame_idx"] for it in extracted], [20, 180, 260])
        for it in extracted:
            self.assertTrue(it["rgb_rectified"])
            self.assertTrue(it["ouster_sync_verified"])
            self.assertEqual(it["rgb_cal_id"], "cam_cal_test_01")
            self.assertEqual(it["data_source"], "official_hf_octosense")
            self.assertIsInstance(it.get("_official_frame_token"), _VerifiedOfficialFrameSource)
            self.assertEqual(len(it["calib_sha256"]), 64)
            expected_ir_idx = int(np.argmin(np.abs(ir_t - it["t_rgb_sec"])))
            self.assertEqual(it["ir_frame_idx"], expected_ir_idx)
            self.assertLessEqual(it["rgb_depth_residual_ms"], octo_cfg["max_rgb_lidar_sync_ms"])
            self.assertLessEqual(it["ir_rgb_residual_ms"], octo_cfg["max_ir_rgb_sync_ms"])

        # Fail-closed checks: video frame count mismatch, non-monotonic infrared/t, missing/mismatched K_rect, and ouster/t drift
        bad_handles_base = (
            {"captions": raw_caps, "embeddings": embs, "metadata": win_meta},
            {
                "timestamps": scan_ts,
                "lidar_indices": lidar_indices,
                "left_img_indices": left_indices,
                "raw_res": np.array([w, h], dtype=np.int32),
                "depth_cm": depth_stack,
                "K_rect": K_rect,
                "R3": R_rect,
            },
            {
                "ouster/t": ouster_t,
                "img/left/t": rgb_t,
                "img/left/intrinsics": K_l,
                "img/left/dist_coeffs": D_l,
                "img/left/resolution": np.array([w, h], dtype=np.int64),
                "img/right/intrinsics": K_r,
                "img/right/dist_coeffs": D_r,
                "calib/imgl_T_imgr": T_lr,
                "infrared/t": ir_t,
            },
        )
        with self.assertRaisesRegex(ValueError, "frame count"):
            extract_octosense_bag_windows_from_handles(
                bag_id="bad_cnt",
                captions_h5=bad_handles_base[0],
                gt_h5=bad_handles_base[1],
                data_h5=bad_handles_base[2],
                decode_rgb_fn=lambda targets: (_decode_rgb(targets)[0], int(rgb_t.size) - 1),
                decode_ir_fn=_decode_ir,
                need_depth=True,
                need_thermal=True,
                data_cfg=data_cfg,
                octo_cfg=octo_cfg,
            )
        non_mono_ir = ir_t.copy()
        non_mono_ir[10] = non_mono_ir[9]
        with self.assertRaisesRegex(ValueError, "monotonic"):
            extract_octosense_bag_windows_from_handles(
                bag_id="bad_mono",
                captions_h5=bad_handles_base[0],
                gt_h5=bad_handles_base[1],
                data_h5={**bad_handles_base[2], "infrared/t": non_mono_ir},
                decode_rgb_fn=_decode_rgb,
                decode_ir_fn=_decode_ir,
                need_depth=True,
                need_thermal=True,
                data_cfg=data_cfg,
                octo_cfg=octo_cfg,
            )
        bad_K_rect = K_rect.copy()
        bad_K_rect[0, 0] += 5.0
        with self.assertRaisesRegex(ValueError, "disagrees"):
            extract_octosense_bag_windows_from_handles(
                bag_id="bad_krect",
                captions_h5=bad_handles_base[0],
                gt_h5={**bad_handles_base[1], "K_rect": bad_K_rect},
                data_h5=bad_handles_base[2],
                decode_rgb_fn=_decode_rgb,
                decode_ir_fn=_decode_ir,
                need_depth=True,
                need_thermal=True,
                data_cfg=data_cfg,
                octo_cfg=octo_cfg,
            )
        # Missing official K_rect MUST fail closed even on Thermal-only Stage 2
        gt_no_krect = {k: v for k, v in bad_handles_base[1].items() if k != "K_rect"}
        with self.assertRaisesRegex(ValueError, "Missing mandatory official rectification"):
            extract_octosense_bag_windows_from_handles(
                bag_id="no_krect_s2",
                captions_h5=bad_handles_base[0],
                gt_h5=gt_no_krect,
                data_h5=bad_handles_base[2],
                decode_rgb_fn=_decode_rgb,
                decode_ir_fn=_decode_ir,
                need_depth=False,
                need_thermal=True,
                data_cfg=data_cfg,
                octo_cfg=octo_cfg,
            )
        # Missing official raw_res MUST fail closed
        gt_no_raw_res = {k: v for k, v in bad_handles_base[1].items() if k != "raw_res"}
        with self.assertRaisesRegex(ValueError, "Missing mandatory official raw_res"):
            extract_octosense_bag_windows_from_handles(
                bag_id="no_raw_res",
                captions_h5=bad_handles_base[0],
                gt_h5=gt_no_raw_res,
                data_h5=bad_handles_base[2],
                decode_rgb_fn=_decode_rgb,
                decode_ir_fn=_decode_ir,
                need_depth=True,
                need_thermal=False,
                data_cfg=data_cfg,
                octo_cfg=octo_cfg,
            )

        # Dual-source ouster/t disagreement MUST fail closed
        drifted_ouster = ouster_t.copy()
        drifted_ouster[3] += 0.005
        with self.assertRaisesRegex(ValueError, "ouster/t"):
            extract_octosense_bag_windows_from_handles(
                bag_id="bad_ouster",
                captions_h5=bad_handles_base[0],
                gt_h5=bad_handles_base[1],
                data_h5={**bad_handles_base[2], "ouster/t": drifted_ouster},
                decode_rgb_fn=_decode_rgb,
                decode_ir_fn=_decode_ir,
                need_depth=True,
                need_thermal=False,
                data_cfg=data_cfg,
                octo_cfg=octo_cfg,
            )

        # Metadata schema validation & session-stratified train bag split
        from src.data.octosense_trimodal import stratify_octosense_train_bags, validate_octosense_metadata_rows

        meta_fixture = [
            {
                "bag_id": f"bag_{s}_{k}",
                "platform": "car",
                "session": s,
                "split": "train",
                "has_seg": True,
                "is_daytime": True,
                "duration_s": 40.0 + 10.0 * k,
                "rgb_cal_id": "cam_cal_01",
                "sensor_dropout": "nan",
            }
            for s in ("sess9", "sess10")
            for k in range(4)
        ]
        norm_meta = validate_octosense_metadata_rows(
            [
                *meta_fixture,
                {
                    "bag_id": "boat_unsplit_01",
                    "platform": "boat",
                    "session": "sess1",
                    "split": "nan",
                    "has_seg": None,
                    "is_daytime": None,
                    "duration_s": 149.3,
                    "rgb_cal_id": "rosbag2_2025_11_20-09_05_55",
                    "sensor_dropout": "nan",
                },
            ],
            target_platform="car",
        )
        car_only_meta = [r for r in norm_meta if r["platform"] == "car"]
        s1_b, s2_b = stratify_octosense_train_bags(car_only_meta)
        self.assertEqual([b["session"] for b in s1_b].count("sess9"), 2)
        self.assertEqual([b["session"] for b in s2_b].count("sess9"), 2)
        self.assertEqual([b["session"] for b in s1_b].count("sess10"), 2)
        self.assertEqual([b["session"] for b in s2_b].count("sess10"), 2)
        ad_b, cf_b, ce_b = partition_stage_train_bags_for_external_calibration(s1_b)
        self.assertEqual((len(ad_b), len(cf_b), len(ce_b)), (2, 1, 1))
        self.assertTrue({b["bag_id"] for b in ad_b}.isdisjoint({b["bag_id"] for b in cf_b}))
        self.assertTrue({b["bag_id"] for b in ad_b}.isdisjoint({b["bag_id"] for b in ce_b}))
        self.assertTrue({b["bag_id"] for b in cf_b}.isdisjoint({b["bag_id"] for b in ce_b}))
        with self.assertRaises(ValueError):
            validate_octosense_metadata_rows([{**meta_fixture[0], "has_seg": "yes"}], target_platform="car")
        with self.assertRaises(ValueError):
            validate_octosense_metadata_rows([{**meta_fixture[0], "has_seg": None}], target_platform="car")

    def test_octosense_three_way_bag_disjoint_and_coviewed_triplets(self):
        from src.config import load_octosense_config
        from src.data.octosense_trimodal import build_octosense_splits_from_frames

        octo_cfg = load_octosense_config()
        data_cfg = dict(octo_cfg["data"], image_size=[8, 8])
        distinct_scenes = [
            "parked red sedans line a narrow cobblestone alley beside vintage lampposts",
            "pedestrians cross a wide downtown boulevard beneath overhead railway arches",
            "delivery trucks unload wooden crates outside an industrial warehouse courtyard",
            "cyclists wait beside concrete barriers near a riverside suspension bridge",
            "school buses stop along a leafy suburban avenue bordered by stone walls",
            "construction cones surround an excavator near a glass office plaza",
            "motorcycles park outside a bakery awning across from a tram shelter",
            "shipping containers stack behind a steel fence along the harbor road",
            "taxis queue beside a marble museum staircase under tall palm trees",
            "fire hydrants and benches border a quiet brick university quadrangle",
            "vans pass beneath a concrete overpass next to soundproof highway panels",
            "shoppers walk past floral kiosks along a sunlit limestone promenade",
        ]
        train_frames = []
        test_frames = []
        for idx in range(8):
            bag_id = f"20260921_bag_train_{idx:02d}"
            emb = np.eye(16, dtype=np.float32)[idx]
            rng = np.random.default_rng(100 + idx)
            train_frames.append(
                dict(
                    bag_id=bag_id,
                    split_pool="train",
                    frame_key=f"{bag_id}:f0010",
                    rgb_frame_idx=10,
                    ir_frame_idx=10,
                    caption=distinct_scenes[idx],
                    embedding=emb,
                    rgb=rng.uniform(0.1, 0.9, size=(8, 8, 3)).astype(np.float32),
                    depth=rng.uniform(0.1, 0.9, size=(8, 8, 3)).astype(np.float32),
                    thermal=rng.uniform(0.1, 0.9, size=(8, 8, 3)).astype(np.float32),
                )
            )
        for j in range(4):
            bag_id = f"20260922_bag_test_{j:02d}"
            emb = np.eye(16, dtype=np.float32)[8 + j]
            rng = np.random.default_rng(300 + j)
            test_frames.append(
                dict(
                    bag_id=bag_id,
                    split_pool="test",
                    frame_key=f"{bag_id}:f0020",
                    rgb_frame_idx=20,
                    ir_frame_idx=20,
                    caption=distinct_scenes[8 + j],
                    embedding=emb,
                    rgb=rng.uniform(0.1, 0.9, size=(8, 8, 3)).astype(np.float32),
                    depth=rng.uniform(0.1, 0.9, size=(8, 8, 3)).astype(np.float32),
                    thermal=rng.uniform(0.1, 0.9, size=(8, 8, 3)).astype(np.float32),
                )
            )

        # Production 30-bag constraint MUST reject a 4-bag input in public from_frames API
        with self.assertRaisesRegex(ValueError, "min_bags"):
            build_octosense_splits_from_frames(
                train_frames[:4],
                train_frames[4:],
                test_frames,
                n_train=4,
                n_test=4,
                seed=42,
                data_cfg=data_cfg,
                octo_cfg=dict(octo_cfg["octosense_benchmark"], calibration_pool_mode="internal_stage_split"),
            )

        octo_internal_cfg = dict(
            octo_cfg["octosense_benchmark"],
            calibration_pool_mode="internal_stage_split",
            min_bags_per_train_stage=4,
            min_bags_test_pool=4,
        )
        bundle = build_octosense_splits_from_frames(
            train_frames[:4],
            train_frames[4:],
            test_frames,
            n_train=4,
            n_test=4,
            seed=42,
            data_cfg=data_cfg,
            octo_cfg=octo_internal_cfg,
        )
        # Plain-dict official_provenance spoofing MUST fail closed
        with self.assertRaisesRegex(ValueError, "_VerifiedOctoSenseProvenance"):
            build_octosense_splits_from_frames(
                train_frames[:4],
                train_frames[4:],
                test_frames,
                n_train=4,
                n_test=4,
                seed=42,
                data_cfg=data_cfg,
                octo_cfg=octo_internal_cfg,
                official_provenance={
                    "data_source": "official_hf_octosense",
                    "hf_revision": "a" * 40,
                    "metadata_file": "metadata.jsonl",
                    "metadata_sha256": "b" * 64,
                    "parquet_scalar_schema_verified": True,
                },
            )
        # Calling external_disjoint_train_bags without explicit calibration pools MUST fail closed
        with self.assertRaisesRegex(ValueError, "external_disjoint_train_bags"):
            build_octosense_splits_from_frames(
                train_frames[:4],
                train_frames[4:],
                test_frames,
                n_train=4,
                n_test=4,
                seed=42,
                data_cfg=data_cfg,
                octo_cfg=octo_cfg["octosense_benchmark"],
            )

        # 7-way pairwise bag-disjoint external calibration pool construction
        ext_scenes = [
            *distinct_scenes,
            "trams glide along steel rails beside an historic clocktower square",
            "cargo vans wait at a tollgate beneath bright highway signboards",
            "joggers pass wooden benches beside an urban canal footbridge",
            "ambulances park outside an emergency entrance under glass canopies",
            "sailboats moor beside granite bollards along a quiet marina quay",
            "tractors stand outside a timber barn beside harvested wheat fields",
            "forklifts stack pallets beneath steel trusses inside a freight terminal",
            "commuters board a ferry beside a glass lighthouse pavilion",
            "bicyclists pass wrought iron gates outside a botanical conservatory",
            "snowplows park beside a cedar chalet beneath pine covered slopes",
            "streetcars turn past a bronze fountain across from a stone cathedral",
            "mail trucks load parcels beside a clockface post office courtyard",
            "tourists gather around an iron gazebo overlooking a botanical pond",
            "boxcars rest along gravel sidings behind a redbrick signal tower",
            "gardeners trim boxwood hedges beside a terraced conservatory walkway",
            "kayakers paddle beneath stone arches along a willow lined canal",
        ]
        seven_pools = [[] for _ in range(7)]
        for p_idx in range(7):
            for k in range(4):
                g_idx = p_idx * 4 + k
                bid = f"ext7_pool{p_idx}_bag{k:02d}"
                rng_p = np.random.default_rng(900 + g_idx)
                seven_pools[p_idx].append(
                    dict(
                        bag_id=bid,
                        frame_key=f"{bid}:f0010",
                        rgb_frame_idx=10,
                        ir_frame_idx=10,
                        caption=ext_scenes[g_idx],
                        embedding=np.eye(32, dtype=np.float32)[g_idx],
                        rgb=rng_p.uniform(0.1, 0.9, size=(8, 8, 3)).astype(np.float32),
                        depth=rng_p.uniform(0.1, 0.9, size=(8, 8, 3)).astype(np.float32),
                        thermal=rng_p.uniform(0.1, 0.9, size=(8, 8, 3)).astype(np.float32),
                    )
                )
        octo_ext_cfg = dict(
            octo_cfg["octosense_benchmark"],
            calibration_pool_mode="external_disjoint_train_bags",
            external_calib_fit_samples=4,
            external_calib_eval_samples=4,
            min_bags_per_train_stage=4,
            min_bags_test_pool=4,
            min_bags_external_calib_split=4,
        )
        ext_bundle = build_octosense_splits_from_frames(
            seven_pools[0],
            seven_pools[3],
            seven_pools[6],
            n_train=4,
            n_test=4,
            seed=42,
            data_cfg=data_cfg,
            octo_cfg=octo_ext_cfg,
            s1_calib_fit_pool=seven_pools[1],
            s1_calib_eval_pool=seven_pools[2],
            s2_calib_fit_pool=seven_pools[4],
            s2_calib_eval_pool=seven_pools[5],
        )
        self.assertEqual(ext_bundle["splits"]["depth"]["counts"], {"train": 4, "calib_fit": 4, "calib_eval": 4, "test": 4})
        self.assertEqual(ext_bundle["splits"]["thermal"]["counts"], {"train": 4, "calib_fit": 4, "calib_eval": 4, "test": 4})
        # Sharing a bag between s1_train and s1_calib_fit MUST fail closed
        leaked_cf = [dict(seven_pools[1][0], bag_id=seven_pools[0][0]["bag_id"]), *seven_pools[1][1:]]
        with self.assertRaisesRegex(ValueError, "bag leak"):
            build_octosense_splits_from_frames(
                seven_pools[0],
                seven_pools[3],
                seven_pools[6],
                n_train=4,
                n_test=4,
                seed=42,
                data_cfg=data_cfg,
                octo_cfg=octo_ext_cfg,
                s1_calib_fit_pool=leaked_cf,
                s1_calib_eval_pool=seven_pools[2],
                s2_calib_fit_pool=seven_pools[4],
                s2_calib_eval_pool=seven_pools[5],
            )
        s1_tr, s1_te = bundle["s1_train"], bundle["s1_test"]
        s2_tr, s2_te = bundle["s2_train"], bundle["s2_test"]
        self.assertEqual((len(s1_tr), len(s1_te), len(s2_tr), len(s2_te)), (4, 4, 4, 4))
        b_s1 = {r["group_id"] for r in s1_tr}
        b_s2 = {r["group_id"] for r in s2_tr}
        b_te = {r["group_id"] for r in s1_te}
        self.assertTrue(b_s1.isdisjoint(b_s2))
        self.assertTrue((b_s1 | b_s2).isdisjoint(b_te))

        max_kw = int(octo_cfg["octosense_benchmark"]["max_distractor_keyword_overlap"])
        m_depth = check_splits(s1_tr, s1_te, require_groups=True, max_keyword_overlap=max_kw)
        m_therm = check_splits(s2_tr, s2_te, require_groups=True, max_keyword_overlap=max_kw)
        self.assertEqual(verify_split_manifest(m_depth, require_groups=True, max_keyword_overlap=max_kw), m_depth)
        self.assertEqual(verify_split_manifest(m_therm, require_groups=True, max_keyword_overlap=max_kw), m_therm)

        for d_row, t_row in zip(s1_te, s2_te, strict=True):
            self.assertEqual(d_row["frame_key"], t_row["frame_key"])
            self.assertEqual(d_row["question"], t_row["question"])
            self.assertEqual(d_row["answer_idx"], t_row["answer_idx"])
            self.assertTrue(np.array_equal(d_row["rgb"], t_row["rgb"]))
            self.assertFalse(np.array_equal(d_row["aux"], t_row["aux"]))

        # Forging a same-bag distractor in an OctoSense manifest must fail closed even after rehashing
        forged = json.loads(json.dumps(m_depth))
        victim = forged["samples"][0]
        wrong_slot = (victim["answer_idx"] + 1) % 4
        donor = next(s for s in forged["samples"] if s["frame_key"] == victim["choice_source_ids"][wrong_slot])
        donor["group_id"] = victim["group_id"]
        donor["group_ids"] = dict(victim["group_ids"])
        self.reject_even_with_rehashed_records(forged)

        # Pickle-free SHA-256-verified bag window cache v3 round-trip, disable switch, and multimodal tamper rejection
        import hashlib
        import os
        from pathlib import Path
        import tempfile
        from unittest.mock import patch as mock_patch
        from src.data.octosense_trimodal import (
            _cache_manifest_digest,
            _load_cached_bag_windows,
            _resolve_octosense_window_cache_dir,
            _save_cached_bag_windows,
        )

        with tempfile.TemporaryDirectory() as cdir:
            with mock_patch.dict(
                os.environ, {"OMNI_OCTOSENSE_WINDOW_CACHE": cdir, "OMNI_DISABLE_OCTOSENSE_WINDOW_CACHE": "1"}
            ):
                self.assertIsNone(_resolve_octosense_window_cache_dir())
            cpath = Path(cdir)
            one_bag_rows = [test_frames[0]]
            _save_cached_bag_windows(
                cpath,
                "testkey",
                one_bag_rows,
                need_depth=True,
                need_thermal=True,
                expected_bag_id=one_bag_rows[0]["bag_id"],
                expected_hw=(8, 8),
            )
            reloaded = _load_cached_bag_windows(
                cpath,
                "testkey",
                need_depth=True,
                need_thermal=True,
                expected_bag_id=one_bag_rows[0]["bag_id"],
                expected_hw=(8, 8),
            )
            self.assertIsNotNone(reloaded)
            self.assertEqual(len(reloaded), 1)
            self.assertTrue(np.array_equal(reloaded[0]["rgb"], one_bag_rows[0]["rgb"]))
            self.assertTrue(np.array_equal(reloaded[0]["depth"], one_bag_rows[0]["depth"]))
            self.assertTrue(np.array_equal(reloaded[0]["thermal"], one_bag_rows[0]["thermal"]))

            # Mismatched expected_bag_id or expected_hw returns None
            self.assertIsNone(
                _load_cached_bag_windows(
                    cpath, "testkey", need_depth=True, need_thermal=True, expected_bag_id="wrong_bag", expected_hw=(8, 8)
                )
            )
            self.assertIsNone(
                _load_cached_bag_windows(
                    cpath, "testkey", need_depth=True, need_thermal=True, expected_bag_id=one_bag_rows[0]["bag_id"], expected_hw=(16, 16)
                )
            )
            # Tampering depth pixels while recomputing npz_sha256 + manifest_sha256 without row_digests MUST be rejected
            meta_json = json.loads((cpath / "testkey.json").read_text(encoding="utf-8"))
            tampered_depth = np.clip(one_bag_rows[0]["depth"].copy() + 0.15, 0.0, 1.0).astype(np.float32)
            np.savez_compressed(
                cpath / "testkey.npz",
                embeddings=np.stack([one_bag_rows[0]["embedding"]], axis=0),
                rgb=np.stack([one_bag_rows[0]["rgb"]], axis=0),
                depth=np.stack([tampered_depth], axis=0),
                thermal=np.stack([one_bag_rows[0]["thermal"]], axis=0),
            )
            forged_depth_meta = copy.deepcopy(meta_json)
            forged_depth_meta["npz_sha256"] = hashlib.sha256((cpath / "testkey.npz").read_bytes()).hexdigest()
            forged_depth_meta["manifest_sha256"] = _cache_manifest_digest(forged_depth_meta)
            (cpath / "testkey.json").write_text(json.dumps(forged_depth_meta), encoding="utf-8")
            self.assertIsNone(
                _load_cached_bag_windows(
                    cpath,
                    "testkey",
                    need_depth=True,
                    need_thermal=True,
                    expected_bag_id=one_bag_rows[0]["bag_id"],
                    expected_hw=(8, 8),
                )
            )
            # Forging data_source="official_hf_octosense" in cache JSON without authentic provenance returns None
            meta_json = json.loads((cpath / "testkey.json").read_text(encoding="utf-8"))
            forged_meta = copy.deepcopy(meta_json)
            forged_meta["rows"][0]["data_source"] = "official_hf_octosense"
            (cpath / "testkey.json").write_text(json.dumps(forged_meta), encoding="utf-8")
            self.assertIsNone(
                _load_cached_bag_windows(
                    cpath,
                    "testkey",
                    need_depth=True,
                    need_thermal=True,
                    expected_bag_id=one_bag_rows[0]["bag_id"],
                    expected_hw=(8, 8),
                )
            )
            # Non-finite NaN tensor values in .npz MUST be rejected even if npz_sha256 is recomputed
            nan_rgb = one_bag_rows[0]["rgb"].copy()
            nan_rgb[0, 0, 0] = np.nan
            np.savez_compressed(
                cpath / "testkey.npz",
                embeddings=np.stack([one_bag_rows[0]["embedding"]], axis=0),
                rgb=np.stack([nan_rgb], axis=0),
                depth=np.stack([one_bag_rows[0]["depth"]], axis=0),
                thermal=np.stack([one_bag_rows[0]["thermal"]], axis=0),
            )
            meta_json["npz_sha256"] = hashlib.sha256((cpath / "testkey.npz").read_bytes()).hexdigest()
            (cpath / "testkey.json").write_text(json.dumps(meta_json), encoding="utf-8")
            self.assertIsNone(
                _load_cached_bag_windows(
                    cpath,
                    "testkey",
                    need_depth=True,
                    need_thermal=True,
                    expected_bag_id=one_bag_rows[0]["bag_id"],
                    expected_hw=(8, 8),
                )
            )
            # Corrupting npz bytes invalidates SHA-256 and returns None (cache miss, never trusts tampered cache)
            (cpath / "testkey.npz").write_bytes(b"corrupted")
            self.assertIsNone(_load_cached_bag_windows(cpath, "testkey", need_depth=True, need_thermal=True))

        # 6. Official train/test bag split role binding and mandatory Parquet SHA-256
        from src.data.octosense_trimodal import _OFFICIAL_PROVENANCE_SECRET, _VerifiedOctoSenseProvenance

        role_prov = _VerifiedOctoSenseProvenance(
            _OFFICIAL_PROVENANCE_SECRET,
            {
                "data_source": "official_hf_octosense",
                "hf_id": "anthonytec2/OctoSense",
                "hf_revision": "a" * 40,
                "metadata_file": "metadata.jsonl",
                "metadata_sha256": "b" * 64,
                "metadata_parquet_sha256": "c" * 64,
                "parquet_scalar_schema_verified": True,
                "total_repo_bags": 2,
            },
            {
                "car/sess01/train_bag": {"platform": "car", "session": "sess01", "split": "train", "rgb_cal_id": "cal01"},
                "car/sess02/test_bag": {"platform": "car", "session": "sess02", "split": "test", "rgb_cal_id": "cal01"},
            },
        )
        role_prov.verify_bag("car/sess01/train_bag", "cal01", expected_split="train")
        role_prov.verify_bag("car/sess02/test_bag", "cal01", expected_split="test")
        with self.assertRaisesRegex(ValueError, "violates expected pool role"):
            role_prov.verify_bag("car/sess02/test_bag", "cal01", expected_split="train")
        with self.assertRaisesRegex(ValueError, "violates expected pool role"):
            role_prov.verify_bag("car/sess01/train_bag", "cal01", expected_split="test")

        # Official window cache v3 writes `bag_split` and rejects missing/mismatched `bag_split`
        with tempfile.TemporaryDirectory() as ocdir:
            ocpath = Path(ocdir)
            off_row = dict(
                test_frames[0],
                bag_id="car/sess01/train_bag",
                data_source="official_hf_octosense",
                rgb_cal_id="cal01",
                rgb_rectified=True,
                ouster_sync_verified=True,
                calib_sha256="d" * 64,
                t_rgb_sec=10.0,
                t_depth_sec=10.002,
                rgb_depth_residual_ms=2.0,
                t_ir_sec=10.005,
                ir_rgb_residual_ms=5.0,
            )
            _save_cached_bag_windows(
                ocpath,
                "offkey",
                [off_row],
                need_depth=True,
                need_thermal=True,
                expected_bag_id="car/sess01/train_bag",
                expected_rgb_cal_id="cal01",
                expected_hw=(8, 8),
                official_provenance=role_prov,
            )
            saved_meta = json.loads((ocpath / "offkey.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_meta["bag_split"], "train")
            self.assertIsNotNone(
                _load_cached_bag_windows(
                    ocpath,
                    "offkey",
                    need_depth=True,
                    need_thermal=True,
                    expected_bag_id="car/sess01/train_bag",
                    expected_rgb_cal_id="cal01",
                    expected_hw=(8, 8),
                    expected_split="train",
                    max_rgb_lidar_sync_ms=15.0,
                    max_ir_rgb_sync_ms=25.0,
                    official_provenance=role_prov,
                )
            )
            # Attempting to load a train-bag cache as `expected_split="test"` MUST fail closed
            self.assertIsNone(
                _load_cached_bag_windows(
                    ocpath,
                    "offkey",
                    need_depth=True,
                    need_thermal=True,
                    expected_bag_id="car/sess01/train_bag",
                    expected_rgb_cal_id="cal01",
                    expected_hw=(8, 8),
                    expected_split="test",
                    official_provenance=role_prov,
                )
            )
            # Removing `bag_split` (set to None) and recomputing manifest_sha256 MUST also be rejected
            no_bs_meta = dict(saved_meta, bag_split=None)
            no_bs_meta["manifest_sha256"] = _cache_manifest_digest(no_bs_meta)
            (ocpath / "offkey.json").write_text(json.dumps(no_bs_meta), encoding="utf-8")
            self.assertIsNone(
                _load_cached_bag_windows(
                    ocpath,
                    "offkey",
                    need_depth=True,
                    need_thermal=True,
                    expected_bag_id="car/sess01/train_bag",
                    expected_rgb_cal_id="cal01",
                    expected_hw=(8, 8),
                    expected_split="train",
                    official_provenance=role_prov,
                )
            )

        no_pq_prov = {k: v for k, v in role_prov.payload.items() if k != "metadata_parquet_sha256"}
        with self.assertRaisesRegex(ValueError, "Malformed OctoSense official provenance"):
            check_splits(
                ext_bundle["s1_train"],
                ext_bundle["s1_test"],
                require_groups=True,
                max_keyword_overlap=14,
                max_sync_residual_ms=15.0,
                provenance_meta=no_pq_prov,
                calib_fit=ext_bundle["s1_calib_fit"],
                calib_eval=ext_bundle["s1_calib_eval"],
            )
