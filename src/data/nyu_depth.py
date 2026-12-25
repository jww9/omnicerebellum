"""Official NYU splits and foreground questions using the published NYU label indices."""
from __future__ import annotations

import random

import numpy as np

from .encoding import (decode_nyu_1indexed_label_mask, encode_depth_pseudo_normal_rgb,
                       pil_to_float_rgb, validate_data_config)
from .split_manager import LETTERS, NYU_FOREGROUND_CLASSES, check_splits, identify, make_question


def build_nyu_vqa_samples(hf_id, n_train, n_test, seed, *, config, revision=None):
    validate_data_config(config)
    if any(type(n) is not int or n < 1 for n in (n_train, n_test)):
        raise ValueError("NYU requires positive train/test counts")
    from datasets import load_dataset

    output = []
    seen_rgb, seen_aux, train_groups = set(), set(), set()
    for split, target in (("train", n_train), ("test", n_test)):
        items = []
        for row in load_dataset(hf_id, split=split, streaming=False, **({"revision": revision} if revision else {})):
            labels = decode_nyu_1indexed_label_mask(row["label"])
            valid = labels[labels >= 0]
            if not valid.size:
                continue
            ids, counts = np.unique(valid, return_counts=True)
            present = dict(zip(ids.tolist(), counts.tolist()))
            minimum = config["min_foreground_fraction"] * valid.size
            eligible = [(n, cid) for cid, n in present.items()
                        if cid in NYU_FOREGROUND_CLASSES and n >= minimum]
            absent = sorted(NYU_FOREGROUND_CLASSES.keys() - present.keys())
            if not eligible or len(absent) < len(LETTERS) - 1:
                continue
            sample = identify(row, "depth", pil_to_float_rgb(row["image"], config["image_size"]),
                              encode_depth_pseudo_normal_rgb(row["depth"], config=config),
                              config["group_fields"])
            if sample["rgb_sha256"] in seen_rgb or sample["aux_sha256"] in seen_aux:
                continue
            if split == "test" and not train_groups.isdisjoint(sample["group_ids"].values()):
                continue
            if split == "train":
                train_groups.update(sample["group_ids"].values())
            seen_rgb.add(sample["rgb_sha256"])
            seen_aux.add(sample["aux_sha256"])
            rng = random.Random(f"{seed}:{sample['sample_id']}")
            winner = max(eligible)[1]
            negative_ids = rng.sample(absent, len(LETTERS) - 1)
            positive = (NYU_FOREGROUND_CLASSES[winner], f"nyu:{winner}")
            negatives = [(NYU_FOREGROUND_CLASSES[c], f"nyu:{c}") for c in negative_ids]
            items.append(make_question(sample, split, positive, negatives, rng))
            if len(items) == target:
                break
        if len(items) != target:
            raise ValueError(f"NYU {split} has only {len(items)} eligible disjoint samples; requested {target}")
        output.append(items)
    train, test = output
    random.Random(seed).shuffle(train)
    check_splits(train, test)
    return train, test
