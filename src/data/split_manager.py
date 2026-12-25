"""Construction-time and independent offline checks for paired, four-way VQA data."""
from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata

import numpy as np

from .encoding import encoder_pixels

# NYU answers refer to the fixed, public dataset taxonomy, never to another image.
NYU_FOREGROUND_CLASSES = {
    2: "cabinet",
    3: "bed",
    4: "chair",
    5: "sofa",
    6: "table",
    7: "door",
    8: "window",
    9: "bookshelf",
    10: "picture",
    11: "counter",
    12: "blinds",
    13: "desk",
    14: "shelves",
    15: "curtain",
    16: "dresser",
    17: "pillow",
    18: "mirror",
    20: "clothes",
    22: "books",
    23: "refrigerator",
    24: "television",
    26: "towel",
    28: "box",
    29: "whiteboard",
    30: "person",
    31: "nightstand",
    32: "toilet",
    33: "sink",
    34: "lamp",
    35: "bathtub",
    36: "bag",
}

_PROMPTS = {
    "depth": "Which primary indoor object is clearly present in this room?",
    "thermal": "Which description accurately matches this street scene?",
}
_DOMAIN_PROMPTS = {
    "octosense": "Which description accurately matches this driving scene?",
}
LETTERS = "ABCD"
ENGLISH_FUNCTION_STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "has", "have", "had", "do", "does", "did",
    "there", "here", "it", "its", "this", "that", "these", "those",
    "with", "without", "in", "into", "on", "onto", "at", "of", "to", "from",
    "by", "for", "and", "or", "as", "but", "if", "than", "then",
    "up", "down", "over", "under", "along", "through", "across", "near", "around",
    "side", "front", "back", "middle", "background", "foreground", "top", "bottom",
    "some", "many", "several", "few", "other", "another",
})


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical(text):
    """Ignore casing, Unicode width, punctuation and repeated whitespace in candidate identity."""
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def content_keywords(text):
    """Extract normalized non-stopword content tokens for FLIR distractor lexical-overlap checks."""
    words = canonical(text).split()
    filtered = {w for w in words if w not in ENGLISH_FUNCTION_STOPWORDS}
    return filtered if filtered else set(words)


def _array_hash(arr):
    array = np.ascontiguousarray(arr)
    if array.ndim != 3 or array.shape[-1] != 3 or not array.size or not np.isfinite(array).all():
        raise ValueError("Expected nonempty finite HWC sensor inputs")
    h = hashlib.sha256(f"{array.dtype}:{array.shape}:".encode())
    h.update(memoryview(array).cast("B"))
    return h.hexdigest()


def _sample_id(modality, rgb_sha, aux_sha):
    return digest(f"{modality}:{rgb_sha}:{aux_sha}")


def identify(row, modality, rgb, aux, fields):
    """Use content IDs, never a row index or the train/test name, to detect replay."""
    rgb_sha, aux_sha = _array_hash(encoder_pixels(rgb)), _array_hash(encoder_pixels(aux))
    sid = _sample_id(modality, rgb_sha, aux_sha)
    group_ids = {}
    for key in fields:
        value = row.get(key)
        if isinstance(value, (str, int, np.integer)) and not isinstance(value, bool):
            raw = str(value).strip().casefold()
            if raw:
                group_ids[key] = digest(key + ":" + raw)
    primary = next(iter(group_ids), None)
    strategy = "group:" + primary if primary else "content"
    group = group_ids.get(primary, sid)
    return dict(modality=modality, rgb=rgb, aux=aux, sample_id=sid, group_id=group,
                group_ids=group_ids, split_strategy=strategy, rgb_sha256=rgb_sha, aux_sha256=aux_sha)


def _question(modality, choices, *, prompt_domain=None):
    header = _DOMAIN_PROMPTS[prompt_domain] if prompt_domain is not None else _PROMPTS[modality]
    options = [f"({letter}) {choice}" for letter, choice in zip(LETTERS, choices)]
    return "\n".join([header, *options, "Answer with a single letter A, B, C, or D."])


def make_question(sample, split, positive, negatives, rng):
    """Each option is a (text, source_id) pair, shuffled together."""
    pairs = [*negatives, positive]
    rng.shuffle(pairs)
    choices, sources = map(list, zip(*pairs))
    answer = pairs.index(positive)
    p_dom = sample.get("prompt_domain")
    return dict(sample, split=split, question=_question(sample["modality"], choices, prompt_domain=p_dom),
                choices=choices, choice_source_ids=sources, true_label_str=positive[0],
                distractor_str=choices[(answer + 1) % len(choices)], answer_idx=answer)


def _record(sample, split):
    p_dom = sample.get("prompt_domain")
    if sample["split"] != split or sample["question"] != _question(sample["modality"], sample["choices"], prompt_domain=p_dom):
        raise ValueError("Split or question was changed after construction")
    rec = {key: sample[key] for key in ("sample_id", "modality", "group_id", "split_strategy",
                                         "split", "answer_idx", "choice_source_ids")}
    if p_dom is not None:
        rec["prompt_domain"] = p_dom
    if "frame_key" in sample:
        rec["frame_key"] = str(sample["frame_key"])
    if p_dom == "octosense":
        rect_raw = sample.get("rgb_rectified", False)
        ouster_raw = sample.get("ouster_sync_verified", False)
        if type(rect_raw) is not bool or type(ouster_raw) is not bool:
            raise ValueError("OctoSense rgb_rectified and ouster_sync_verified must be strict booleans")
        src_tag = sample.get("data_source", "synthetic_fixture")
        if src_tag not in ("official_hf_octosense", "synthetic_fixture"):
            raise ValueError(f"Invalid OctoSense data_source: {src_tag!r}")
        rec["data_source"] = src_tag
        rec["rgb_cal_id"] = sample.get("rgb_cal_id")
        rec["ouster_sync_verified"] = ouster_raw
        rec["rgb_rectified"] = rect_raw
        rec["calib_sha256"] = sample.get("calib_sha256")
        rec["t_rgb_sec"] = (
            round(float(sample["t_rgb_sec"]), 6) if sample.get("t_rgb_sec") is not None else None
        )
        rec["t_aux_sec"] = (
            round(float(sample["t_aux_sec"]), 6) if sample.get("t_aux_sec") is not None else None
        )
        rec["sync_residual_ms"] = (
            round(float(sample["sync_residual_ms"]), 4) if sample.get("sync_residual_ms") is not None else None
        )
    rec["group_ids"] = dict(sample["group_ids"])
    rec["choice_source_ids"] = list(sample["choice_source_ids"])
    for key in ("rgb", "aux"):
        rec[key + "_sha256"] = _array_hash(encoder_pixels(sample[key]))
        rec[key + "_float_sha256"] = _array_hash(sample[key])
    rec["question_sha256"] = digest(sample["question"])
    rec["choice_sha256"] = [digest(canonical(s)) for s in sample["choices"]]
    rec["true_sha256"] = digest(canonical(sample["true_label_str"]))
    rec["distractor_sha256"] = digest(canonical(sample["distractor_str"]))
    if sample["modality"] == "thermal" or p_dom == "octosense":
        true_words = content_keywords(sample["true_label_str"])
        rec["max_distractor_overlap"] = max(
            len(true_words & content_keywords(choice))
            for idx, choice in enumerate(sample["choices"])
            if idx != sample["answer_idx"]
        )
    return rec


def _summary(
    records,
    require_groups,
    max_keyword_overlap=None,
    max_sync_residual_ms=None,
    provenance_meta=None,
):
    if not isinstance(records, list) or not records:
        raise ValueError("Empty split manifest")
    has_ext_calib = any(isinstance(r, dict) and r.get("split") in ("calib_fit", "calib_eval") for r in records)
    counts = (
        {"train": 0, "calib_fit": 0, "calib_eval": 0, "test": 0}
        if has_ext_calib
        else {"train": 0, "test": 0}
    )
    by_id, groups, captions, strategies = {}, {}, set(), set()
    seen = {k + suffix: set() for k in ("rgb", "aux") for suffix in ("_sha256", "_float_sha256")}
    has_octosense = False
    all_hw_synced = True
    all_official_records = True
    max_obs_sync_ms = 0.0
    modality = records[0]["modality"]
    if modality not in _PROMPTS:
        raise ValueError("Unknown modality")
    for item in records:
        split, sid, group = item["split"], item["sample_id"], item["group_id"]
        if split not in counts or item["modality"] != modality:
            raise ValueError("Expected exactly one modality with train and test splits")
        counts[split] += 1
        strategy = item["split_strategy"]
        ids = item["group_ids"]
        if not isinstance(ids, dict) or any(not re.fullmatch(r"[\w.-]+", k) for k in ids):
            raise ValueError("Invalid grouping keys")
        strategies.add(tuple(sorted(ids)))
        if strategy == "content":
            if sid != group or ids:
                raise ValueError("Bad content fallback ID")
        elif not re.fullmatch(r"group:[\w.-]+", strategy):
            raise ValueError("Unknown grouping strategy")
        elif ids.get(strategy.removeprefix("group:")) != group:
            raise ValueError("Inconsistent primary source group")
        for source_id in ids.values():
            if groups.setdefault(source_id, split) != split:
                raise ValueError("Cross-split source group")
        if sid != _sample_id(modality, item["rgb_sha256"], item["aux_sha256"]) or sid in by_id:
            raise ValueError("Invalid or duplicate sample ID")
        by_id[sid] = item
        for key, hashes in seen.items():
            if item[key] in hashes:
                raise ValueError(f"Duplicate image in {key}")
            hashes.add(item[key])
        opts, src, answer = item["choice_sha256"], item["choice_source_ids"], item["answer_idx"]
        if not all(isinstance(x, list) and len(x) == len(set(x)) == len(LETTERS) for x in (opts, src)):
            raise ValueError("Every question requires four distinct choices and sources")
        for h in (group, *ids.values(), item["question_sha256"], *[item[k] for k in seen], *opts):
            if not re.fullmatch(r"[a-f0-9]{64}", h) or h == digest(""):
                raise ValueError("Missing or malformed content hash")
        if type(answer) is not int or answer not in range(len(LETTERS)) or item["true_sha256"] != opts[answer]:
            raise ValueError("Missing or invalid correct answer")
        if item["distractor_sha256"] != opts[(answer + 1) % len(opts)]:
            raise ValueError("Invalid distractor")
        p_dom = item.get("prompt_domain")
        if p_dom is not None and p_dom not in _DOMAIN_PROMPTS:
            raise ValueError(f"Unknown prompt_domain: {p_dom}")
        if "frame_key" in item and (not re.fullmatch(r"[a-f0-9]{64}", str(item["frame_key"]))):
            raise ValueError("Malformed frame_key content hash")
        if p_dom == "octosense":
            has_octosense = True
            rect_flag = item.get("rgb_rectified")
            ouster_flag = item.get("ouster_sync_verified", False)
            if type(rect_flag) is not bool or type(ouster_flag) is not bool:
                raise ValueError("Missing or non-boolean rgb_rectified / ouster_sync_verified flag on OctoSense record")
            src_tag = item.get("data_source", "synthetic_fixture")
            if src_tag not in ("official_hf_octosense", "synthetic_fixture"):
                raise ValueError(f"Unknown OctoSense data_source: {src_tag!r}")
            cal_id = item.get("rgb_cal_id")
            if src_tag != "official_hf_octosense" or not isinstance(cal_id, str) or not cal_id.strip():
                all_official_records = False
            cal_h = item.get("calib_sha256")
            t_rgb = item.get("t_rgb_sec")
            t_aux = item.get("t_aux_sec")
            res_ms = item.get("sync_residual_ms")
            if rect_flag:
                if not isinstance(cal_h, str) or not re.fullmatch(r"[a-f0-9]{64}", cal_h):
                    raise ValueError("Rectified OctoSense record missing valid 64-hex calib_sha256")
            if any(v is not None for v in (t_rgb, t_aux, res_ms)):
                if not all(
                    isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
                    for v in (t_rgb, t_aux, res_ms)
                ):
                    raise ValueError("Incomplete or non-finite OctoSense main-clock timestamps")
                res_f = float(res_ms)
                exp_res_ms = abs(float(t_aux) - float(t_rgb)) * 1000.0
                if res_f < 0.0 or abs(res_f - exp_res_ms) > 0.02:
                    raise ValueError(f"Inconsistent OctoSense sync_residual_ms={res_f} vs |t_aux-t_rgb|={exp_res_ms}")
                if max_sync_residual_ms is not None and res_f > float(max_sync_residual_ms) + 1.0e-6:
                    raise ValueError(
                        f"OctoSense sync_residual_ms {res_f:.4f} exceeds max_sync_residual_ms={max_sync_residual_ms}"
                    )
                max_obs_sync_ms = max(max_obs_sync_ms, res_f)
                if not rect_flag or not ouster_flag:
                    all_hw_synced = False
            else:
                all_hw_synced = False
        else:
            all_hw_synced = False
            all_official_records = False
        if modality == "thermal" or p_dom == "octosense":
            expected_owner = item.get("frame_key", sid) if p_dom == "octosense" else sid
            if src[answer] != expected_owner or opts[answer] in captions:
                raise ValueError("Duplicate scene caption or incorrect owner")
            overlap = item.get("max_distractor_overlap")
            if type(overlap) is not int or overlap < 0:
                raise ValueError("Missing or invalid distractor keyword overlap count")
            if max_keyword_overlap is not None and overlap > max_keyword_overlap:
                raise ValueError("Distractor exceeds configured max_keyword_overlap")
            captions.add(opts[answer])
    if not all(counts.values()):
        raise ValueError("All active splits (train/test and optional calib_fit/calib_eval) must be nonempty")
    grouped = len(strategies) == 1 and () not in strategies
    if require_groups and not grouped:
        raise ValueError("No consistent scene or sequence grouping; diagnostic use only")
    vocabulary = {f"nyu:{k}": digest(canonical(v)) for k, v in NYU_FOREGROUND_CLASSES.items()}
    by_owner = {it.get("frame_key", it["sample_id"]): it for it in records}
    for item in records:
        p_dom = item.get("prompt_domain")
        for idx, (src, caption) in enumerate(zip(item["choice_source_ids"], item["choice_sha256"])):
            if modality == "depth" and p_dom is None:
                if vocabulary.get(src) != caption:
                    raise ValueError("Unknown NYU vocabulary source")
            elif p_dom == "octosense":
                cand = by_owner.get(src)
                if cand is None or cand["split"] != item["split"] or cand["true_sha256"] != caption:
                    raise ValueError("Invalid or cross-split OctoSense candidate source")
                if idx != item["answer_idx"] and cand["group_id"] == item["group_id"]:
                    raise ValueError("OctoSense distractor came from same recording bag as target")
            elif (src not in by_id or by_id[src]["split"] != item["split"]
                  or by_id[src]["true_sha256"] != caption):
                raise ValueError("Invalid or cross-split FLIR candidate source")
    fingerprint = digest(json.dumps(records, sort_keys=True, separators=(",", ":"), allow_nan=False))
    out = dict(counts=counts, group_verified=grouped, samples=records, split_sha256=fingerprint)
    if has_octosense:
        prov_ok = (
            isinstance(provenance_meta, dict)
            and provenance_meta.get("data_source") == "official_hf_octosense"
            and provenance_meta.get("metadata_file") == "metadata.jsonl"
            and provenance_meta.get("parquet_scalar_schema_verified") is True
            and bool(re.fullmatch(r"[0-9a-f]{40}", str(provenance_meta.get("hf_revision", ""))))
            and bool(re.fullmatch(r"[0-9a-f]{64}", str(provenance_meta.get("metadata_sha256", ""))))
            and (
                bool(re.fullmatch(r"[0-9a-f]{64}", str(provenance_meta.get("metadata_parquet_sha256", ""))))
            )
        )
        out["hardware_sync_verified"] = bool(all_hw_synced)
        out["official_dataset_verified"] = bool(all_hw_synced and all_official_records and prov_ok)
        out["max_observed_sync_residual_ms"] = round(max_obs_sync_ms, 4) if all_hw_synced else None
        if provenance_meta is not None:
            if not prov_ok:
                raise ValueError("Malformed OctoSense official provenance metadata")
            out["provenance"] = dict(provenance_meta)
    return out


def check_splits(
    train,
    test,
    *,
    require_groups=False,
    max_keyword_overlap=None,
    max_sync_residual_ms=None,
    provenance_meta=None,
    calib_fit=None,
    calib_eval=None,
):
    """Retain an ordered, non-image manifest of the *actual* evaluation (and optional external calibration) inputs."""
    if (calib_fit is None) != (calib_eval is None):
        raise ValueError("External calib_fit and calib_eval splits must be supplied together or omitted together")
    split_pairs = (
        (("train", train), ("test", test))
        if calib_fit is None
        else (("train", train), ("calib_fit", calib_fit), ("calib_eval", calib_eval), ("test", test))
    )
    records = [_record(s, split) for split, rows in split_pairs for s in rows]
    return _summary(
        records,
        require_groups,
        max_keyword_overlap=max_keyword_overlap,
        max_sync_residual_ms=max_sync_residual_ms,
        provenance_meta=provenance_meta,
    )


def verify_split_manifest(
    manifest,
    *,
    require_groups=False,
    max_keyword_overlap=None,
    max_sync_residual_ms=None,
):
    """Recheck structure, provenance and fingerprint without loading datasets or a model."""
    try:
        verified = _summary(
            manifest["samples"],
            require_groups,
            max_keyword_overlap=max_keyword_overlap,
            max_sync_residual_ms=max_sync_residual_ms,
            provenance_meta=manifest.get("provenance"),
        )
        if (type(manifest["group_verified"]) is not bool
                or any(type(v) is not int for v in manifest["counts"].values())
                or manifest != verified):
            raise ValueError("Split manifest does not match its samples")
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Malformed split manifest") from exc
    return manifest
