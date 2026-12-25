"""Append-only run directories with an reproducible input/config/profile/ablation snapshot."""
from functools import lru_cache
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
import subprocess
from datetime import datetime, timezone
from uuid import uuid4

from src.config import (
    ABLATION_EXPECTED_SHA256,
    ABLATIONS_DIR,
    ALLOWED_PATCHES,
    DEFAULT_PROFILE,
    NYU_FLIR_CONFIG,
    NYU_FLIR_CONFIG_EXPECTED_SHA256,
    OCTOSENSE_ABLATION_EXPECTED_SHA256,
    OCTOSENSE_ABLATIONS_DIR,
    OCTOSENSE_CONFIG,
    OCTOSENSE_CONFIG_EXPECTED_SHA256,
    OCTOSENSE_PROTOCOL_PATCHES,
    REGISTERED_PROFILES,
    PROFILE_EXPECTED_SHA256,
    PROFILE_EXPECTED_TOKEN_DIMS,
    PROFILE_PATCH_KEYS,
    ROOT,
    _verify_immutable_sha256,
    leaves,
    load_config,
    load_octosense_config,
    read_yaml,
    resolve_backbone_id,
    validate_cli_config_paths,
)
from .registry import protocol, resolve_arms, resolve_octosense_arms


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def fingerprint(obj):
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


def summarize_calibration_diagnostics(cal_diag: dict) -> dict:
    """Compact manifest-level integrity summary for standalone `calibration_diagnostics.json`."""
    summary: dict[str, dict[str, dict]] = {}
    for arm_name in sorted(cal_diag):
        arm_rep = cal_diag[arm_name]
        if not isinstance(arm_rep, dict):
            continue
        st_out: dict[str, dict] = {}
        for st in (1, 2):
            st_rep = arm_rep.get(str(st)) if str(st) in arm_rep else arm_rep.get(st)
            if not isinstance(st_rep, dict):
                continue
            st_out[str(st)] = {
                "applied": bool(st_rep.get("applied", False)),
                "reason": st_rep.get("reason"),
                "native_rgb_rms": st_rep.get("native_rgb_rms"),
                "descriptor_schema": st_rep.get("descriptor_schema"),
                "three_way_group_disjoint": bool(st_rep.get("three_way_group_disjoint", False)),
                "heldout_calib_eval_present": isinstance(st_rep.get("heldout_calib_eval"), dict),
                "heldout_wake_eval_present": isinstance(st_rep.get("heldout_wake_eval"), dict),
            }
        summary[str(arm_name)] = st_out
    return summary


def write(path, obj):
    path = Path(path)
    tmp = path.with_name("." + path.name + "." + uuid4().hex)
    tmp.write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
                   + "\n", encoding="utf-8")
    tmp.replace(path)


def new_run(root, prefix: str = "NYU-FLIR-2B"):
    run = Path(root) / (f"{prefix}-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid4().hex[:12])
    run.mkdir(parents=True, exist_ok=False)
    return run


def provenance():
    src = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
           for p in sorted((ROOT / "src").rglob("*.py"))}
    packaged = ROOT / "configs" / "source_snapshot.json"
    if packaged.is_file() and not (ROOT / ".git").exists():
        record = json.loads(packaged.read_text())
        if record["source_sha256"] != fingerprint(src):
            raise ValueError("Bundle code differs from packaging manifest")
        return record
    commit, dirty = None, None
    if (ROOT / ".git").exists():
        def git(*args):
            return subprocess.check_output(["git", *args], text=True, cwd=ROOT).strip()
        commit = git("rev-parse", "HEAD")
        dirty = bool(git("status", "--porcelain", "--", "src", "configs", "tests", "scripts"))
    return dict(commit=commit, dirty=dirty, source_sha256=fingerprint(src))


def versions(*, include_octosense_io: bool = False):
    out = {"python": platform.python_version(), "platform": platform.platform()}
    libs = ("huggingface_hub", "numpy", "torch", "transformers", "datasets", "Pillow", "PyYAML")
    if include_octosense_io:
        libs = (*libs, "h5py", "hdf5plugin", "av", "opencv-python-headless", "pyarrow")
    for lib in libs:
        try:
            out[lib] = version(lib)
        except PackageNotFoundError:
            out[lib] = None
    return out


@lru_cache(maxsize=1)
def _registered_ablation_index() -> tuple[tuple[tuple[tuple[str, object], ...], str, str], ...]:
    if not ABLATIONS_DIR.is_dir():
        return ()
    _verify_immutable_sha256(NYU_FLIR_CONFIG, NYU_FLIR_CONFIG_EXPECTED_SHA256, "configs/nyu_flir_2b.yaml")
    base_leaves = dict(leaves(read_yaml(NYU_FLIR_CONFIG)))
    entries = []
    for cand in sorted(ABLATIONS_DIR.glob("*.yaml")):
        expected_sha = ABLATION_EXPECTED_SHA256.get(cand.name)
        if expected_sha is None:
            raise ValueError(f"Unregistered ablation file in configs/ablations/: {cand.name}")
        sha = _verify_immutable_sha256(cand, expected_sha, f"ablation {cand.name}")
        cand_cfg = load_config(NYU_FLIR_CONFIG, cand, strict_paths=True)
        cand_delta = tuple(sorted((k, v) for k, v in leaves(cand_cfg) if base_leaves[k] != v))
        rel = cand.resolve().relative_to(ROOT.resolve()).as_posix()
        entries.append((cand_delta, rel, sha))
    return tuple(entries)


@lru_cache(maxsize=1)
def _registered_octosense_ablation_index() -> tuple[tuple[tuple[tuple[str, object], ...], str, str], ...]:
    _verify_immutable_sha256(OCTOSENSE_CONFIG, OCTOSENSE_CONFIG_EXPECTED_SHA256, "configs/octosense_8b.yaml")
    base_cfg = read_yaml(OCTOSENSE_CONFIG)
    base_leaves = dict(leaves(base_cfg))
    entries = []
    if ABLATIONS_DIR.is_dir():
        for cand in sorted(ABLATIONS_DIR.glob("*.yaml")):
            expected_sha = ABLATION_EXPECTED_SHA256.get(cand.name)
            if expected_sha is None:
                raise ValueError(f"Unregistered ablation file in configs/ablations/: {cand.name}")
            sha = _verify_immutable_sha256(cand, expected_sha, f"ablation {cand.name}")
            patch_leaves = dict(leaves(read_yaml(cand)))
            if all(base_leaves.get(k) == v for k, v in patch_leaves.items()):
                continue
            cand_cfg = load_octosense_config(OCTOSENSE_CONFIG, cand, strict_paths=True)
            cand_delta = tuple(sorted((k, v) for k, v in leaves(cand_cfg) if base_leaves[k] != v))
            rel = cand.resolve().relative_to(ROOT.resolve()).as_posix()
            entries.append((cand_delta, rel, sha))
    if OCTOSENSE_ABLATIONS_DIR.is_dir():
        for cand in sorted(OCTOSENSE_ABLATIONS_DIR.glob("*.yaml")):
            expected_sha = OCTOSENSE_ABLATION_EXPECTED_SHA256.get(cand.name)
            if expected_sha is None:
                raise ValueError(f"Unregistered OctoSense ablation file in configs/octosense_ablations/: {cand.name}")
            sha = _verify_immutable_sha256(cand, expected_sha, f"OctoSense ablation {cand.name}")
            cand_cfg = load_octosense_config(OCTOSENSE_CONFIG, cand, strict_paths=True)
            cand_delta = tuple(sorted((k, v) for k, v in leaves(cand_cfg) if base_leaves[k] != v))
            rel = cand.resolve().relative_to(ROOT.resolve()).as_posix()
            entries.append((cand_delta, rel, sha))
    return tuple(entries)


def _match_registered_ablation(delta: dict, *, m3: bool = False) -> tuple[str | None, str | None]:
    if not delta:
        return None, None
    target = tuple(sorted(delta.items()))
    idx = _registered_octosense_ablation_index() if m3 else _registered_ablation_index()
    matches = [(rel, sha) for cand_delta, rel, sha in idx if cand_delta == target]
    if len(matches) == 1:
        return matches[0]
    return None, None


def _validate_octosense_experiment(
    cfg,
    seed,
    *,
    profile: str = DEFAULT_PROFILE,
    ablation_path=None,
):
    _verify_immutable_sha256(OCTOSENSE_CONFIG, OCTOSENSE_CONFIG_EXPECTED_SHA256, "configs/octosense_8b.yaml")
    if profile != DEFAULT_PROFILE:
        raise ValueError("OctoSense protocol does not accept 2B --profile overrides")
    base = read_yaml(OCTOSENSE_CONFIG)
    original = dict(leaves(base))
    arms = resolve_octosense_arms(cfg)
    delta = {key: val for key, val in leaves(cfg) if original[key] != val}
    if type(seed) is not int or seed not in base["project"]["eval_seeds"]:
        raise ValueError("Unregistered seed")
    allowed_octo = ALLOWED_PATCHES | OCTOSENSE_PROTOCOL_PATCHES
    if len(delta) > 1 or not delta.keys() <= allowed_octo:
        raise ValueError("Unregistered OctoSense benchmark change")

    ablation_file = None
    ablation_sha = None
    if ablation_path is not None:
        validate_cli_config_paths(
            OCTOSENSE_CONFIG, ablation_path=ablation_path, profile=DEFAULT_PROFILE, expected_base=OCTOSENSE_CONFIG
        )
        ab_res = Path(ablation_path).resolve()
        if cfg != load_octosense_config(OCTOSENSE_CONFIG, ab_res, strict_paths=True):
            raise ValueError("Effective OctoSense config disagrees with --ablation file")
        ablation_file = ab_res.relative_to(ROOT.resolve()).as_posix()
        exp_sha = (
            OCTOSENSE_ABLATION_EXPECTED_SHA256[ab_res.name]
            if ab_res.parent == OCTOSENSE_ABLATIONS_DIR.resolve()
            else ABLATION_EXPECTED_SHA256[ab_res.name]
        )
        ablation_sha = _verify_immutable_sha256(ab_res, exp_sha, ab_res.name)
    elif delta:
        ablation_file, ablation_sha = _match_registered_ablation(delta, m3=True)
        if ablation_file is None or ablation_sha is None:
            raise ValueError("Unregistered single-factor OctoSense benchmark change: no matching YAML in configs/ablations/ or configs/octosense_ablations/")
    elif (arms[-1]["rgb_token_descriptor_dim"], arms[-1]["aux_token_descriptor_dim"]) != PROFILE_EXPECTED_TOKEN_DIMS["2b_asym"]:
        raise ValueError("OctoSense main arm dimensions mismatch immutable (7, 4) schema")

    if delta and arms == resolve_octosense_arms(base):
        raise ValueError("Patch has no effect on the executed OctoSense plan")

    proto = protocol("octosense_8b")

    return {
        "protocol": proto,
        "profile": DEFAULT_PROFILE,
        "profile_file": None,
        "profile_file_sha256": None,
        "ablation_file": ablation_file,
        "ablation_file_sha256": ablation_sha,
        "seed": seed,
        "arms": arms,
        "ablation": delta,
        "effective_config": cfg,
        "config_sha256": fingerprint(cfg),
        "backbone_id": resolve_backbone_id(cfg),
        "aux_encoder_mode": cfg["backbone"]["aux_encoder_mode"],
    }


def validate_experiment(
    cfg,
    seed,
    mode: str = "nyu_flir_2b",
    *,
    profile: str = DEFAULT_PROFILE,
    ablation_path=None,
):
    if mode == "octosense_8b" or (mode == "preflight" and "octosense_benchmark" in cfg):
        return _validate_octosense_experiment(
            cfg,
            seed,
            profile=profile,
            ablation_path=ablation_path,
        )
    if "octosense_benchmark" in cfg:
        raise ValueError(f"OctoSense configuration is incompatible with mode={mode!r}")
    _verify_immutable_sha256(NYU_FLIR_CONFIG, NYU_FLIR_CONFIG_EXPECTED_SHA256, "configs/nyu_flir_2b.yaml")
    if profile not in REGISTERED_PROFILES:
        raise ValueError(f"Unregistered profile: {profile!r}")
    base = read_yaml(NYU_FLIR_CONFIG)
    original = dict(leaves(base))
    arms = resolve_arms(cfg)
    delta = {key: val for key, val in leaves(cfg) if original[key] != val}
    if type(seed) is not int or seed not in base["project"]["eval_seeds"]:
        raise ValueError("Unregistered seed")
    if mode == "probe_stage2" and (delta or profile != DEFAULT_PROFILE or ablation_path is not None):
        raise ValueError("probe_stage2 runs the fixed diagnostic protocol and does not accept --ablation or --profile")

    profile_file = None
    profile_sha = None
    ablation_file = None
    ablation_sha = None

    if profile != DEFAULT_PROFILE:
        if ablation_path is not None:
            raise ValueError("Cannot combine --ablation with a non-default --profile")
        expected_cfg = load_config(NYU_FLIR_CONFIG, profile=profile, strict_paths=True)
        if cfg != expected_cfg or not delta or not (set(delta.keys()) <= PROFILE_PATCH_KEYS[profile]):
            raise ValueError(f"Config does not match pre-registered profile {profile!r}")
        p_path = REGISTERED_PROFILES[profile].resolve()
        profile_file = p_path.relative_to(ROOT.resolve()).as_posix()
        profile_sha = hashlib.sha256(p_path.read_bytes()).hexdigest()
        if profile_sha != PROFILE_EXPECTED_SHA256[profile]:
            raise ValueError(f"Profile {profile!r} SHA-256 mismatch against immutable registry")
        if (arms[-1]["rgb_token_descriptor_dim"], arms[-1]["aux_token_descriptor_dim"]) != PROFILE_EXPECTED_TOKEN_DIMS[profile]:
            raise ValueError(f"Profile {profile!r} resolved arm dimensions mismatch immutable registry")
    else:
        if len(delta) > 1 or not delta.keys() <= ALLOWED_PATCHES:
            raise ValueError("Unregistered benchmark change")
        if ablation_path is not None:
            validate_cli_config_paths(NYU_FLIR_CONFIG, ablation_path=ablation_path, profile=DEFAULT_PROFILE)
            ab_res = Path(ablation_path).resolve()
            if cfg != load_config(NYU_FLIR_CONFIG, ab_res, strict_paths=True):
                raise ValueError("Effective config disagrees with --ablation file")
            ablation_file = ab_res.relative_to(ROOT.resolve()).as_posix()
            ablation_sha = _verify_immutable_sha256(ab_res, ABLATION_EXPECTED_SHA256[ab_res.name], ab_res.name)
        elif delta:
            ablation_file, ablation_sha = _match_registered_ablation(delta)
            if ablation_file is None or ablation_sha is None:
                raise ValueError("Unregistered single-factor benchmark change: no matching YAML in configs/ablations/")
        elif (arms[-1]["rgb_token_descriptor_dim"], arms[-1]["aux_token_descriptor_dim"]) != PROFILE_EXPECTED_TOKEN_DIMS[DEFAULT_PROFILE]:
            raise ValueError("Default profile arm dimensions mismatch immutable registry")

    if delta and arms == resolve_arms(base):
        raise ValueError("Patch has no effect on the executed plan")

    return {
        "protocol": protocol(mode),
        "profile": profile,
        "profile_file": profile_file,
        "profile_file_sha256": profile_sha,
        "ablation_file": ablation_file,
        "ablation_file_sha256": ablation_sha,
        "seed": seed,
        "arms": arms,
        "ablation": delta,
        "effective_config": cfg,
        "config_sha256": fingerprint(cfg),
        "backbone_id": resolve_backbone_id(cfg),
        "aux_encoder_mode": cfg["backbone"]["aux_encoder_mode"],
    }


def build_manifest(cfg, mode, seed, *, profile: str = DEFAULT_PROFILE, ablation_path=None):
    if mode not in ("nyu_flir_2b", "probe_stage2", "octosense_8b", "preflight"):
        raise ValueError("Unsupported mode. Choose preflight, probe_stage2, nyu_flir_2b, or octosense_8b.")
    is_octo = mode == "octosense_8b" or (mode == "preflight" and "octosense_benchmark" in cfg)
    return {
        **validate_experiment(cfg, seed, mode=mode, profile=profile, ablation_path=ablation_path),
        "mode": mode,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source": provenance(),
        "environment": versions(include_octosense_io=is_octo),
    }
