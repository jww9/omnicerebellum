"""Split by recording before drawing any FLIR distractors. No global caption pool."""
from __future__ import annotations

import random

from .encoding import encode_thermal_intensity_rgb, pil_to_float_rgb, validate_data_config
from .split_manager import LETTERS, check_splits, canonical, content_keywords, identify, make_question


def _partition(groups, n_train, n_test):
    """Choose disjoint whole groups with >= n_train and >= n_test examples without straddling splits."""
    available = sum(map(len, groups.values()))
    if available < n_train + n_test or len(groups) < 2:
        return None
    # Pass 1: exact bounded subset-sum so tight group counts still partition cleanly.
    assignments = {0: ()}
    for group, frames in groups.items():
        for size, chosen in list(assignments.items()):
            count = size + len(frames)
            if count > available - n_test:
                continue
            if count >= n_train:
                return set((*chosen, group))
            assignments.setdefault(count, (*chosen, group))
    # Pass 2: greedy whole-group partition when large uneven groups overshoot exact bounds,
    # keeping 100% strict group disjointness across train and test.
    ordered = sorted(groups.items(), key=lambda kv: (-len(kv[1]), str(kv[0])))
    train_groups, train_count, test_count = set(), 0, 0
    for grp, frames in ordered:
        if train_count < n_train and (available - (train_count + len(frames))) >= n_test:
            train_groups.add(grp)
            train_count += len(frames)
        else:
            test_count += len(frames)
    if train_count >= n_train and test_count >= n_test:
        return train_groups
    return None


def _select_low_overlap_subset(pool, count, max_overlap):
    """Select `count` items from `pool` where every item has >= 3 peers with content-keyword overlap <= max_overlap."""
    n_wrong = len(LETTERS) - 1
    m = len(pool)
    if m < count:
        return None
    all_kws = [content_keywords(it["caption"]) for it in pool]

    def _build_adj(indices):
        k = len(indices)
        adj = [set() for _ in range(k)]
        for a in range(k):
            ka = all_kws[indices[a]]
            for b in range(a + 1, k):
                if len(ka & all_kws[indices[b]]) <= max_overlap:
                    adj[a].add(b)
                    adj[b].add(a)
        return adj

    first_indices = list(range(count))
    first_adj = _build_adj(first_indices)
    if all(len(nb) >= n_wrong for nb in first_adj):
        return [pool[i] for i in first_indices]

    if m > count:
        adj = _build_adj(list(range(m)))
        alive = set(range(m))
        while len(alive) > count:
            worst = min(alive, key=lambda i: (len(adj[i]), -i))
            alive.remove(worst)
            for nb in adj[worst]:
                adj[nb].discard(worst)
            adj[worst].clear()
        if all(len(adj[i]) >= n_wrong for i in alive):
            return [pool[i] for i in sorted(alive)]
    return None


def _format_split(items, split, seed, config):
    questions = []
    keywords = [content_keywords(it["caption"]) for it in items]
    n_wrong = len(LETTERS) - 1
    for idx, item in enumerate(items):
        rng = random.Random(f"{seed}:{item['sample_id']}")
        candidates = [
            i for i in range(len(items))
            if i != idx and len(keywords[idx] & keywords[i]) <= config["max_keyword_overlap"]
        ]
        if len(candidates) < n_wrong:
            raise ValueError(
                f"Fail-closed FLIR distractor check: sample {item['sample_id']} in {split} split has only "
                f"{len(candidates)} peers within max_keyword_overlap={config['max_keyword_overlap']} (need {n_wrong})"
            )
        selected = rng.sample(candidates, n_wrong)
        positive = item["caption"], item["sample_id"]
        negatives = [(items[j]["caption"], items[j]["sample_id"]) for j in selected]
        questions.append(make_question(item, split, positive, negatives, rng))
    return questions


def build_flir_vqa_samples(hf_id, n_train, n_test, seed, *, config, revision=None):
    """Use a deterministic grouped split independent of model seed and option order."""
    validate_data_config(config)
    if any(type(n) is not int or n < len(LETTERS) for n in (n_train, n_test)):
        raise ValueError("FLIR requires at least four distinct examples per split")
    from datasets import load_dataset

    groups, owner = {}, {}
    seen_rgb, seen_aux, seen_captions = set(), set(), set()
    needed = n_train + n_test
    collected = 0
    train_items = test_items = None

    def _try_finalize():
        selected = _partition(groups, n_train, n_test)
        if selected is None:
            return None, None
        tr_pool = [it for gk, rows in groups.items() if gk in selected for it in rows]
        te_pool = [it for gk, rows in groups.items() if gk not in selected for it in rows]
        tr_sel = _select_low_overlap_subset(tr_pool, n_train, config["max_keyword_overlap"])
        if tr_sel is None:
            return None, None
        te_sel = _select_low_overlap_subset(te_pool, n_test, config["max_keyword_overlap"])
        if te_sel is None:
            return None, None
        return tr_sel, te_sel

    for row in load_dataset(hf_id, split="train", streaming=False, **({"revision": revision} if revision else {})):
        raw = row.get("image_caption")
        if not isinstance(raw, str):
            continue
        caption = " ".join(raw.split())
        caption_key = canonical(caption)
        if not caption_key or len(caption) < config["min_caption_chars"] or caption_key in seen_captions:
            continue
        sample = identify(row, "thermal", pil_to_float_rgb(row["rgb"], config["image_size"]),
                          encode_thermal_intensity_rgb(row["ir"], config=config),
                          config["group_fields"])
        if sample["rgb_sha256"] in seen_rgb or sample["aux_sha256"] in seen_aux:
            continue
        # Merge connected records across ALL configured acquisition fields.
        # A unique sequence_id must not conceal a shared video_id, or vice versa.
        ids = set(sample["group_ids"].values()) or {sample["sample_id"]}
        matches = sorted({owner[gid] for gid in ids if gid in owner})
        root = matches[0] if matches else sample["group_id"]
        group = groups.setdefault(root, [])
        for old in matches[1:]:
            group.extend(groups.pop(old))
            for gid, assigned in list(owner.items()):
                if assigned == old:
                    owner[gid] = root
        for gid in ids:
            owner[gid] = root
        cap = 2 * max(n_train, n_test)
        if len(group) >= cap:
            del group[cap:]
            continue
        seen_rgb.add(sample["rgb_sha256"])
        seen_aux.add(sample["aux_sha256"])
        seen_captions.add(caption_key)
        group.append(dict(sample, caption=caption))
        collected += 1
        if collected >= needed and (collected - needed) % 16 == 0:
            train_items, test_items = _try_finalize()
            if train_items is not None and test_items is not None:
                break

    if train_items is None or test_items is None:
        train_items, test_items = _try_finalize()
    if train_items is None or test_items is None:
        raise ValueError(
            f"Insufficient disjoint FLIR groups or low-overlap captions (<= {config['max_keyword_overlap']}) for {n_train}/{n_test}"
        )

    train = _format_split(train_items, "train", seed, config)
    test = _format_split(test_items, "test", seed, config)
    check_splits(train, test, max_keyword_overlap=config["max_keyword_overlap"])
    return train, test
