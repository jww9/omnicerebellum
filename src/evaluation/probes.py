"""2B// interventions with q25 worst-patch wake telemetry and unconfounded single-factor causal probes."""
from __future__ import annotations

import random

import numpy as np

try:
    import torch
    _NO_GRAD = torch.no_grad
except ImportError:  # pragma: no cover - allows offline result verification without local PyTorch
    torch = None  # type: ignore

    def _NO_GRAD():  # type: ignore
        def _wrap(fn):
            return fn
        return _wrap

from src.experiments.corruption import spatial_token_permutation_order
from src.extensions.dormancy import apply_proportional_safety_envelope_torch
from src.extensions.think_gate import compute_conflict_think_escalation

FULLFRAME_PAIR_REGIMES = ("clean", "dark", "glare", "fault")
PAIR_REGIMES = ("clean", "dark", "glare", "local_glare", "raw_fault", "fault")
FULLFRAME_SWAP_REGIMES = ("dark", "glare")
SWAP_REGIMES = ("dark", "glare", "local_glare")
SYNC_3S_REGIMES = ("3S_sync_clean", "3S_sync_dark", "3S_sync_glare", "3S_sync_fault")


def compose(depth, thermal, seed, index):
    order = list(range(4))
    random.Random(f"{seed}:composition:{index}").shuffle(order)
    fields = ("true_label_str", "distractor_str")
    choices = [
        f"Indoor object: {depth[fields[j // 2]]} | Street thermal scene: {thermal[fields[j % 2]]}"
        for j in order
    ]
    if len(set(choices)) != 4:
        raise ValueError("Ambiguous joint question")
    text = "Which joint statement describes the indoor and street streams?\n"
    text += "\n".join(f"({letter}) {value}" for letter, value in zip("ABCD", choices))
    return text + "\nAnswer with a single letter A, B, C, or D.", order.index(0)


def composition_answer(seed, index):
    order = list(range(4))
    random.Random(f"{seed}:composition:{index}").shuffle(order)
    return order.index(0)


def _record(arm, probe, sid, answer, logits, tokens, weights=()):
    if logits.shape != (4,) or not torch.isfinite(logits).all():
        raise ValueError("Invalid four-choice logits")
    return dict(
        arm=arm,
        probe=probe,
        sample_id=sid,
        answer=answer,
        logits=logits.detach().float().cpu().tolist(),
        tokens=tokens,
        weights=[float(x) for x in weights],
    )


@_NO_GRAD()
def baseline(backbone, rows, stage):
    one = torch.ones((), device=backbone.device)
    for row in rows:
        for key in ("clean", "dark", "glare", "local_glare"):
            logits = backbone.forward_vlm_4choice(row["rgb_" + key], [], row["question"], one, "none", False)
            yield _record("B0", f"s{stage}_{key}", row["sample_id"], row["answer_idx"], logits, 0)


def _resolve_pair_bundles(row: dict, regime: str):
    if regime == "fault":
        return row["rgb_clean"], row["aux_fault"]
    if regime == "raw_fault":
        return row["rgb_clean"], row["aux_raw_fault"]
    return row["rgb_" + regime], row["aux_clean"]


def _scale_aux_vector_into_safety_envelope(vec, *, cap: float, min_eps: float):
    """Delegate to unified `apply_proportional_safety_envelope_torch` contract (`src/extensions/dormancy.py`)."""
    return apply_proportional_safety_envelope_torch(vec, cap=cap, min_eps=min_eps)


@_NO_GRAD()
def pair(trainer, row, stage, regime, *, before=False, exchange="normal", scorer_mask=None):
    """
    Evaluate a 2-stream regime under strictly single-factor interventions:
      - `normal` / `swap`: full pipeline evaluation vs full inter-stream reliability swap `(pr, pa) <-> (pa, pr)`
      - `fixed` / `fixed_swap`: pure scalar SDPA fixed-budget (`64` tokens, no token vectors, no DeepStack gate)
        differing ONLY by swapping scalar `(pr, pa) <-> (pa, pr)`
      - `tokfixed` / `tokperm`: pure spatial-token fixed-budget (`64` tokens, identical scalar `(pr, pa)`,
        identical DeepStack configuration) differing ONLY by rank-reversing `rgb_tok_pi`
    """
    if exchange not in ("normal", "swap", "fixed", "fixed_swap", "tokfixed", "tokperm"):
        raise ValueError(f"Unsupported exchange mode: {exchange}")
    arm = trainer.arm
    rgb, aux = _resolve_pair_bundles(row, regime)
    pr, pa, p_rgb_int, p_aux_int, a_aux = trainer.score_pair_components(rgb, aux, stage)
    fixed = exchange in ("fixed", "fixed_swap", "tokfixed", "tokperm")

    # Compute intrinsic RGB spatial token vector & quantile BEFORE dormancy router evaluation
    router = trainer.router(stage)
    rgb_tok_int = trainer.get_rgb_intrinsic_token_scores(rgb, stage)
    q_rgb_low = (
        float(np.quantile(rgb_tok_int.detach().float().cpu().numpy(), float(router.wake_rgb_token_quantile)))
        if (router.wake_need_mode == "min_global_q_low" and rgb_tok_int is not None)
        else (
            trainer.get_rgb_intrinsic_token_quantile(rgb, stage)
            if router.wake_need_mode == "min_global_q_low" else None
        )
    )

    active_tokens = trainer.tokens(aux, stage, trainer.active_k)
    proj_summary = active_tokens.detach().float().mean(dim=0).cpu().numpy()
    ev_base = router.evaluate(
        rgb["summary"],
        proj_summary,
        pi_rgb_fused=float(pr),
        p_rgb_int=float(p_rgb_int),
        p_aux_int=float(p_aux_int),
        a_aux=float(a_aux),
        q_rgb_low=q_rgb_low,
    )
    min_eps = float(trainer.rel["min_precision_eps"])
    if arm["use_reliability"] and arm["use_dormancy"] and router.wake_rule == "fault_safe_utility":
        safe_cap = torch.as_tensor(ev_base.p_aux_safe, device=pa.device, dtype=pa.dtype)
        pa = torch.clamp(torch.minimum(pa, safe_cap), min=min_eps, max=1.0)

    if exchange in ("swap", "fixed_swap"):
        pr, pa = pa, pr
        if exchange == "swap":
            p_rgb_int, p_aux_int = p_aux_int, p_rgb_int
            # Keep q_rgb_low strictly derived from the RGB intrinsic token vector (never forged from swapped scalar)
            ev = router.evaluate(
                rgb["summary"],
                proj_summary,
                pi_rgb_fused=float(pr),
                p_rgb_int=float(p_rgb_int),
                p_aux_int=float(p_aux_int),
                a_aux=float(a_aux),
                q_rgb_low=q_rgb_low,
            )
        else:
            ev = ev_base
    else:
        ev = ev_base

    is_p2f = arm["routing_mode"] == "p2f_prune"
    p2f_dynamic = bool(is_p2f and not fixed)
    dynamic = bool(arm["use_dormancy"] and not fixed)
    if p2f_dynamic:
        tokens, p2f_tok_pi, _ = trainer.select_p2f_tokens(aux, stage)
        chosen_k = len(tokens)
    else:
        p2f_tok_pi = None
        chosen_k = trainer.active_k if (not dynamic or ev.awake) else trainer.shell_k
    rgb_tok_pi, aux_raw_patch_pi, aux_tok_pi = trainer.get_token_pi_pair(rgb, aux, stage, chosen_k)
    if p2f_tok_pi is not None:
        aux_tok_pi = p2f_tok_pi
    apply_aux_cap = bool(
        arm["use_reliability"]
        and arm["use_dormancy"]
        and router.wake_rule == "fault_safe_utility"
        and exchange not in ("swap", "fixed_swap")
    )

    shell_patch_pi = None
    if p2f_dynamic:
        pass
    elif chosen_k == trainer.active_k:
        tokens = active_tokens
    else:
        shell_patch_pi = (
            _scale_aux_vector_into_safety_envelope(aux_raw_patch_pi, cap=ev_base.p_aux_safe, min_eps=min_eps)
            if (aux_raw_patch_pi is not None and apply_aux_cap)
            else aux_raw_patch_pi
        )
        tokens = trainer.tokens(aux, stage, trainer.shell_k, patch_weights=shell_patch_pi)

    perm_order = None
    if exchange == "tokperm" and rgb_tok_pi is not None:
        perm_arr = spatial_token_permutation_order(rgb_tok_pi.detach().float().cpu().numpy())
        perm_order = [int(i) for i in perm_arr.tolist()]
        rgb_tok_pi = rgb_tok_pi[torch.as_tensor(perm_arr, device=rgb_tok_pi.device, dtype=torch.long)]

    if exchange in ("fixed", "fixed_swap"):
        use_token_vectors = False
        eff_gate_ds = False
    elif exchange == "swap":
        use_token_vectors = False
        eff_gate_ds = bool(arm["gate_deepstack"])
    else:
        use_token_vectors = True
        eff_gate_ds = bool(arm["gate_deepstack"])

    eff_rgb_tok = rgb_tok_pi if use_token_vectors else None
    eff_aux_tok = aux_tok_pi if use_token_vectors else None
    if eff_aux_tok is not None and apply_aux_cap:
        eff_aux_tok = _scale_aux_vector_into_safety_envelope(eff_aux_tok, cap=ev_base.p_aux_safe, min_eps=min_eps)
    eff_gate_ds_tok = bool(eff_gate_ds and arm.get("gate_deepstack_tokenwise", False) and eff_rgb_tok is not None)
    eff_ds_power = float(arm.get("deepstack_gate_power", 1.0)) if eff_gate_ds else 1.0

    track_mass = regime == "local_glare" and exchange in ("normal", "tokfixed", "tokperm") and not before
    mode = arm["routing_mode"] if arm["inject_attention"] else "none"
    aux_entry = (tokens, pa, eff_aux_tok) if eff_aux_tok is not None else (tokens, pa)
    logits = trainer.backbone.forward_vlm_4choice(
        rgb,
        [aux_entry],
        row["question"],
        pr,
        mode,
        eff_gate_ds,
        bias_cross_stream_visual=arm.get("bias_cross_stream_visual", False),
        pi_rgb_tokens=eff_rgb_tok,
        gate_deepstack_tokenwise=eff_gate_ds_tok,
        deepstack_gate_power=eff_ds_power,
        record_attn_mass=track_mass,
    )

    name = f"s{stage}_{regime}" + ("_before" if before else "")
    if exchange != "normal":
        name += "_" + exchange
    wake_reason = "p2f_pruned" if p2f_dynamic else (ev.wake_reason if dynamic else "fixed_active")
    record = _record(arm["name"], name, row["sample_id"], row["answer_idx"], logits, len(tokens), (pr, pa))
    rgb_desc_dim = int(arm.get("rgb_token_descriptor_dim", trainer._rgb_token_descriptor_dim() if trainer.use_token_spatial else 0))
    aux_desc_dim = int(arm.get("aux_token_descriptor_dim", trainer._aux_token_descriptor_dim() if trainer.use_token_spatial else 0))
    record.update(
        wake_rule=router.wake_rule,
        wake_need_mode=router.wake_need_mode,
        wake_reason=wake_reason,
        rgb_token_desc_dim=rgb_desc_dim,
        aux_token_desc_dim=aux_desc_dim,
        p_rgb_intrinsic=ev.p_rgb_intrinsic,
        p_rgb_token_q=ev.p_rgb_token_q,
        p_rgb_effective=ev.p_rgb_effective,
        p_aux_intrinsic=ev.p_aux_intrinsic,
        peer_agreement_aux=ev.peer_agreement_aux,
        a_aux_gated=ev.a_aux_gated,
        p_aux_safe=ev.p_aux_safe,
        utility_score=ev.utility_score,
        surprise=ev.surprise_score,
        wake_threshold=ev.wake_threshold,
        effective_aux_safety_floor=float(router.aux_safety_floor),
        selected_tokens=len(tokens),
        aux_patch_count=int(len(aux["aux_patches"])),
    )
    if rgb_tok_int is not None:
        record["rgb_token_pi_intrinsic"] = [float(v) for v in rgb_tok_int.detach().float().cpu().tolist()]
    if shell_patch_pi is not None and exchange != "swap":
        record["aux_shell_patch_pi"] = [float(v) for v in shell_patch_pi.detach().float().cpu().tolist()]
    if eff_aux_tok is not None:
        record["aux_routed_token_pi"] = [float(v) for v in eff_aux_tok.detach().float().cpu().tolist()]
    if track_mass:
        attn_diag = getattr(trainer.backbone, "last_attention_diagnostics", None)
        if attn_diag is None or not attn_diag.modality_attn_mass or attn_diag.span0_token_attn_mass is None:
            raise RuntimeError(f"Missing required SDPA attention-mass diagnostics on {arm['name']} {name}")
        record["modality_attn_mass"] = [
            float(attn_diag.modality_attn_mass.get(0, 0.0)),
            float(attn_diag.modality_attn_mass.get(1, 0.0)),
        ]
        record["rgb_token_attn_mass"] = [float(v) for v in attn_diag.span0_token_attn_mass]
        if eff_rgb_tok is not None:
            record["rgb_token_pi"] = [float(v) for v in eff_rgb_tok.detach().float().cpu().tolist()]
        if exchange == "tokperm" and perm_order is not None:
            record["rgb_token_perm_order"] = perm_order
        if exchange == "normal":
            if scorer_mask is None or "local_glare_token_mask" not in scorer_mask:
                raise ValueError(f"Missing required scorer local_glare_token_mask on sample {row['sample_id']}")
            record["glare_token_mask"] = list(scorer_mask["local_glare_token_mask"])
    if regime == "raw_fault" and exchange == "normal" and not before:
        if scorer_mask is None or "raw_fault_token_mask" not in scorer_mask:
            raise ValueError(f"Missing required scorer raw_fault_token_mask on sample {row['sample_id']}")
        record["raw_fault_token_mask"] = list(scorer_mask["raw_fault_token_mask"])
        if aux_raw_patch_pi is not None:
            record["aux_token_pi"] = [float(v) for v in aux_raw_patch_pi.detach().float().cpu().tolist()]
    return record


@_NO_GRAD()
def joint(trainer, depth, thermal, index, count, seed, *, composition):
    # 3S-A rejects a faulty unrelated stream; 3S-B composes two unrelated clean auxiliary streams under degraded RGB.
    key = "rgb_glare" if index % 2 == 0 else "rgb_dark"
    use_depth = index < count // 2
    target = depth if composition or use_depth else thermal
    rgb = target[key]
    fault_key = "aux_raw_fault" if (index // 2) % 2 == 0 else "aux_fault"
    d = depth["aux_clean" if composition or use_depth else fault_key]
    t = thermal["aux_clean" if composition or not use_depth else fault_key]
    if composition:
        question, answer = compose(depth, thermal, seed, index)
    else:
        question, answer = target["question"], target["answer_idx"]

    pr1, pd, pr1_int, pd_int, ad_peer = trainer.score_pair_components(rgb, d, 1, extra_peer_summaries=[t["summary"]])
    pr2, pt, pr2_int, pt_int, at_peer = trainer.score_pair_components(rgb, t, 2, extra_peer_summaries=[d["summary"]])
    pr = torch.stack((pr1, pr2)).mean()
    pr_int = 0.5 * (float(pr1_int) + float(pr2_int))

    arm = trainer.arm
    min_eps = float(trainer.rel["min_precision_eps"])
    d_act = trainer.tokens(d, 1, trainer.active_k)
    t_act = trainer.tokens(t, 2, trainer.active_k)
    r1 = trainer.router(1)
    r2 = trainer.router(2)
    rgb_int_s1 = trainer.get_rgb_intrinsic_token_scores(rgb, 1)
    rgb_int_s2 = trainer.get_rgb_intrinsic_token_scores(rgb, 2)
    q1 = (
        float(np.quantile(rgb_int_s1.detach().float().cpu().numpy(), float(r1.wake_rgb_token_quantile)))
        if (r1.wake_need_mode == "min_global_q_low" and rgb_int_s1 is not None)
        else (trainer.get_rgb_intrinsic_token_quantile(rgb, 1) if r1.wake_need_mode == "min_global_q_low" else None)
    )
    q2 = (
        float(np.quantile(rgb_int_s2.detach().float().cpu().numpy(), float(r2.wake_rgb_token_quantile)))
        if (r2.wake_need_mode == "min_global_q_low" and rgb_int_s2 is not None)
        else (trainer.get_rgb_intrinsic_token_quantile(rgb, 2) if r2.wake_need_mode == "min_global_q_low" else None)
    )
    q_joint = (0.5 * (float(q1) + float(q2))) if (q1 is not None and q2 is not None) else None
    ev_d = r1.evaluate(
        rgb["summary"],
        d_act.detach().float().mean(0).cpu().numpy(),
        pi_rgb_fused=float(pr),
        p_rgb_int=pr_int,
        p_aux_int=float(pd_int),
        a_aux=float(ad_peer),
        q_rgb_low=q_joint if r1.wake_need_mode == "min_global_q_low" else None,
    )
    ev_t = r2.evaluate(
        rgb["summary"],
        t_act.detach().float().mean(0).cpu().numpy(),
        pi_rgb_fused=float(pr),
        p_rgb_int=pr_int,
        p_aux_int=float(pt_int),
        a_aux=float(at_peer),
        q_rgb_low=q_joint if r2.wake_need_mode == "min_global_q_low" else None,
    )
    if arm["use_dormancy"]:
        kd = trainer.active_k if ev_d.awake else trainer.shell_k
        kt = trainer.active_k if ev_t.awake else trainer.shell_k
        if arm["use_reliability"] and r1.wake_rule == "fault_safe_utility":
            pd = torch.clamp(
                torch.minimum(pd, torch.as_tensor(ev_d.p_aux_safe, device=pd.device, dtype=pd.dtype)),
                min=min_eps, max=1.0,
            )
        if arm["use_reliability"] and r2.wake_rule == "fault_safe_utility":
            pt = torch.clamp(
                torch.minimum(pt, torch.as_tensor(ev_t.p_aux_safe, device=pt.device, dtype=pt.dtype)),
                min=min_eps, max=1.0,
            )
    else:
        kd = kt = trainer.active_k

    rgb_tok_s1, d_raw_pi, d_tok_pi = trainer.get_token_pi_pair(rgb, d, 1, kd)
    rgb_tok_s2, t_raw_pi, t_tok_pi = trainer.get_token_pi_pair(rgb, t, 2, kt)
    d_shell_pi = None
    t_shell_pi = None
    if kd != trainer.active_k:
        d_shell_pi = (
            _scale_aux_vector_into_safety_envelope(d_raw_pi, cap=ev_d.p_aux_safe, min_eps=min_eps)
            if (d_raw_pi is not None and arm["use_dormancy"] and arm["use_reliability"] and r1.wake_rule == "fault_safe_utility")
            else d_raw_pi
        )
    if kt != trainer.active_k:
        t_shell_pi = (
            _scale_aux_vector_into_safety_envelope(t_raw_pi, cap=ev_t.p_aux_safe, min_eps=min_eps)
            if (t_raw_pi is not None and arm["use_dormancy"] and arm["use_reliability"] and r2.wake_rule == "fault_safe_utility")
            else t_raw_pi
        )
    if arm["use_dormancy"] and arm["use_reliability"]:
        if r1.wake_rule == "fault_safe_utility" and d_tok_pi is not None:
            d_tok_pi = _scale_aux_vector_into_safety_envelope(d_tok_pi, cap=ev_d.p_aux_safe, min_eps=min_eps)
        if r2.wake_rule == "fault_safe_utility" and t_tok_pi is not None:
            t_tok_pi = _scale_aux_vector_into_safety_envelope(t_tok_pi, cap=ev_t.p_aux_safe, min_eps=min_eps)
    if rgb_tok_s1 is not None and rgb_tok_s2 is not None:
        rgb_tok = 0.5 * (rgb_tok_s1 + rgb_tok_s2)
    else:
        rgb_tok = None

    d_toks = d_act if kd == trainer.active_k else trainer.tokens(d, 1, trainer.shell_k, patch_weights=d_shell_pi)
    t_toks = t_act if kt == trainer.active_k else trainer.tokens(t, 2, trainer.shell_k, patch_weights=t_shell_pi)
    e1 = (d_toks, pd, d_tok_pi) if d_tok_pi is not None else (d_toks, pd)
    e2 = (t_toks, pt, t_tok_pi) if t_tok_pi is not None else (t_toks, pt)
    entries = [e1, e2]

    mode = arm["routing_mode"] if arm["inject_attention"] else "none"
    logits = trainer.backbone.forward_vlm_4choice(
        rgb,
        entries,
        question,
        pr,
        mode,
        arm["gate_deepstack"],
        bias_cross_stream_visual=arm.get("bias_cross_stream_visual", False),
        pi_rgb_tokens=rgb_tok,
        gate_deepstack_tokenwise=bool(arm.get("gate_deepstack_tokenwise", False) and rgb_tok is not None),
        deepstack_gate_power=float(arm.get("deepstack_gate_power", 1.0)),
    )
    rec = _record(
        arm["name"],
        "3S-B" if composition else "3S-A",
        depth["sample_id"] + "/" + thermal["sample_id"],
        answer,
        logits,
        len(d_toks) + len(t_toks),
        (pr, pd, pt),
    )
    rgb_desc_dim = int(arm.get("rgb_token_descriptor_dim", trainer._rgb_token_descriptor_dim() if trainer.use_token_spatial else 0))
    aux_desc_dim = int(arm.get("aux_token_descriptor_dim", trainer._aux_token_descriptor_dim() if trainer.use_token_spatial else 0))
    dyn_joint = bool(arm["use_dormancy"])
    rec["rgb_token_desc_dim"] = rgb_desc_dim
    rec["aux_token_desc_dim"] = aux_desc_dim
    rec["joint_routing"] = {
        "q_rgb_aggregation_semantics": "two_stage_q25_heuristic_mean" if q_joint is not None else "global_mean",
        "s1": {
            "wake_rule": r1.wake_rule,
            "wake_need_mode": r1.wake_need_mode,
            "wake_reason": ev_d.wake_reason if dyn_joint else "fixed_active",
            "rgb_token_desc_dim": rgb_desc_dim,
            "aux_token_desc_dim": aux_desc_dim,
            "p_rgb_intrinsic": ev_d.p_rgb_intrinsic,
            "q_rgb_stage_own": q1,
            "p_rgb_token_q": ev_d.p_rgb_token_q,
            "p_rgb_effective": ev_d.p_rgb_effective,
            "p_aux_intrinsic": ev_d.p_aux_intrinsic,
            "peer_agreement_aux": ev_d.peer_agreement_aux,
            "a_aux_gated": ev_d.a_aux_gated,
            "p_aux_safe": ev_d.p_aux_safe,
            "utility_score": ev_d.utility_score,
            "surprise": ev_d.surprise_score,
            "wake_threshold": ev_d.wake_threshold,
            "effective_aux_safety_floor": float(r1.aux_safety_floor),
            "selected_tokens": len(d_toks),
            "aux_patch_count": int(len(d["aux_patches"])),
            "rgb_token_pi_intrinsic": (
                [float(v) for v in rgb_int_s1.detach().float().cpu().tolist()] if rgb_int_s1 is not None else None
            ),
            "aux_routed_token_pi": (
                [float(v) for v in d_tok_pi.detach().float().cpu().tolist()] if d_tok_pi is not None else None
            ),
            "aux_shell_patch_pi": (
                [float(v) for v in d_shell_pi.detach().float().cpu().tolist()] if d_shell_pi is not None else None
            ),
        },
        "s2": {
            "wake_rule": r2.wake_rule,
            "wake_need_mode": r2.wake_need_mode,
            "wake_reason": ev_t.wake_reason if dyn_joint else "fixed_active",
            "rgb_token_desc_dim": rgb_desc_dim,
            "aux_token_desc_dim": aux_desc_dim,
            "p_rgb_intrinsic": ev_t.p_rgb_intrinsic,
            "q_rgb_stage_own": q2,
            "p_rgb_token_q": ev_t.p_rgb_token_q,
            "p_rgb_effective": ev_t.p_rgb_effective,
            "p_aux_intrinsic": ev_t.p_aux_intrinsic,
            "peer_agreement_aux": ev_t.peer_agreement_aux,
            "a_aux_gated": ev_t.a_aux_gated,
            "p_aux_safe": ev_t.p_aux_safe,
            "utility_score": ev_t.utility_score,
            "surprise": ev_t.surprise_score,
            "wake_threshold": ev_t.wake_threshold,
            "effective_aux_safety_floor": float(r2.aux_safety_floor),
            "selected_tokens": len(t_toks),
            "aux_patch_count": int(len(t["aux_patches"])),
            "rgb_token_pi_intrinsic": (
                [float(v) for v in rgb_int_s2.detach().float().cpu().tolist()] if rgb_int_s2 is not None else None
            ),
            "aux_routed_token_pi": (
                [float(v) for v in t_tok_pi.detach().float().cpu().tolist()] if t_tok_pi is not None else None
            ),
            "aux_shell_patch_pi": (
                [float(v) for v in t_shell_pi.detach().float().cpu().tolist()] if t_shell_pi is not None else None
            ),
        },
    }
    return rec


@_NO_GRAD()
def conflict(trainer, thermal, index, mismatch):
    row = thermal[index]
    other = thermal[(index + len(thermal) // 2) % len(thermal)] if mismatch else row
    rgb, aux = row["rgb_clean"], other["aux_clean"]
    pr, pa, p_rgb_int, p_aux_int, _ = trainer.score_pair_components(rgb, aux, 2)
    proj_summary = trainer.projected_summary(aux, 2)
    surprise = trainer.router(2).compute_cross_modal_surprise(rgb["summary"], proj_summary)
    return dict(
        arm=trainer.arm["name"],
        probe="alert_mismatch" if mismatch else "alert_clean",
        sample_id=row["sample_id"],
        peer_id=other["sample_id"],
        weights=[float(pr), float(pa)],
        intrinsic_weights=[float(p_rgb_int), float(p_aux_int)],
        surprise=float(surprise),
    )


def alert_triggered(row, cfg):
    threshold = cfg["method"]["counterfactual_dream"]["think_conflict_thresh"]
    w_src = row.get("intrinsic_weights", row["weights"])
    return compute_conflict_think_escalation(w_src[0], w_src[1], row["surprise"], threshold)[0]


def after_training(trainer, depth, thermal, seed, scorer_masks=None):
    masks = scorer_masks or {1: {}, 2: {}}
    for stage, rows in enumerate((depth, thermal), start=1):
        stage_masks = masks.get(stage, {})
        for row in rows:
            sm = stage_masks.get(str(row["sample_id"]))
            for regime in PAIR_REGIMES:
                yield pair(trainer, row, stage, regime, scorer_mask=sm)
            for exch in ("tokfixed", "tokperm"):
                yield pair(trainer, row, stage, "local_glare", exchange=exch, scorer_mask=sm)
            if stage == 2:
                for regime in SWAP_REGIMES:
                    for swap in ("swap", "fixed", "fixed_swap"):
                        yield pair(trainer, row, 2, regime, exchange=swap, scorer_mask=sm)
    for i, (d, t) in enumerate(zip(depth, thermal, strict=True)):
        for composition in (False, True):
            yield joint(trainer, d, t, i, len(depth), seed, composition=composition)
        if trainer.cfg["method"]["counterfactual_dream"]["track_conflict"]:
            for mismatch in (False, True):
                yield conflict(trainer, thermal, i, mismatch)


def _resolve_sync_3s_bundles(depth_row: dict, thermal_row: dict, index: int, count: int, sync_regime: str):
    if (
        depth_row.get("frame_key") is None
        or depth_row.get("frame_key") != thermal_row.get("frame_key")
        or depth_row["question"] != thermal_row["question"]
        or depth_row["answer_idx"] != thermal_row["answer_idx"]
    ):
        raise ValueError("OctoSense synchronized 3-sensor evaluation requires co-viewed same-frame depth & thermal rows")
    if sync_regime == "3S_sync_clean":
        return depth_row["rgb_clean"], depth_row["aux_clean"], thermal_row["aux_clean"]
    if sync_regime == "3S_sync_dark":
        return depth_row["rgb_dark"], depth_row["aux_clean"], thermal_row["aux_clean"]
    if sync_regime == "3S_sync_glare":
        rgb_k = "rgb_glare" if index % 2 == 0 else "rgb_local_glare"
        return depth_row[rgb_k], depth_row["aux_clean"], thermal_row["aux_clean"]
    if sync_regime == "3S_sync_fault":
        rgb_k = "rgb_glare" if index % 2 == 0 else "rgb_dark"
        fault_k = "aux_raw_fault" if (index // 2) % 2 == 0 else "aux_fault"
        depth_faulty = index < count // 2
        d_b = depth_row[fault_k if depth_faulty else "aux_clean"]
        t_b = thermal_row["aux_clean" if depth_faulty else fault_k]
        return depth_row[rgb_k], d_b, t_b
    raise ValueError(f"Unknown synchronized 3-sensor regime: {sync_regime}")


@_NO_GRAD()
def baseline_sync_3s(backbone, depth_rows, thermal_rows):
    """Single-RGB frozen VLM reference (`B0`) on the exact 4 synchronized OctoSense test regimes."""
    one = torch.ones((), device=backbone.device)
    count = len(depth_rows)
    for i, (d_row, t_row) in enumerate(zip(depth_rows, thermal_rows, strict=True)):
        for s_reg in SYNC_3S_REGIMES:
            rgb, _, _ = _resolve_sync_3s_bundles(d_row, t_row, i, count, s_reg)
            logits = backbone.forward_vlm_4choice(rgb, [], d_row["question"], one, "none", False)
            yield _record("B0", s_reg, str(d_row["frame_key"]), d_row["answer_idx"], logits, 0)


@_NO_GRAD()
def joint_sync(trainer, depth_row, thermal_row, index: int, count: int, *, sync_regime: str):
    """True hardware-synchronized same-scene 3-sensor (`RGB + Depth + Thermal`) evaluation on frame `frame_key`."""
    rgb, d, t = _resolve_sync_3s_bundles(depth_row, thermal_row, index, count, sync_regime)
    question, answer = depth_row["question"], depth_row["answer_idx"]

    pr1, pd, pr1_int, pd_int, ad_peer = trainer.score_pair_components(rgb, d, 1, extra_peer_summaries=[t["summary"]])
    pr2, pt, pr2_int, pt_int, at_peer = trainer.score_pair_components(rgb, t, 2, extra_peer_summaries=[d["summary"]])
    pr = torch.stack((pr1, pr2)).mean()
    pr_int = 0.5 * (float(pr1_int) + float(pr2_int))

    arm = trainer.arm
    is_p2f = arm["routing_mode"] == "p2f_prune"
    min_eps = float(trainer.rel["min_precision_eps"])
    d_act = trainer.tokens(d, 1, trainer.active_k)
    t_act = trainer.tokens(t, 2, trainer.active_k)
    r1 = trainer.router(1)
    r2 = trainer.router(2)
    rgb_int_s1 = trainer.get_rgb_intrinsic_token_scores(rgb, 1)
    rgb_int_s2 = trainer.get_rgb_intrinsic_token_scores(rgb, 2)
    q1 = (
        float(np.quantile(rgb_int_s1.detach().float().cpu().numpy(), float(r1.wake_rgb_token_quantile)))
        if (r1.wake_need_mode == "min_global_q_low" and rgb_int_s1 is not None)
        else (trainer.get_rgb_intrinsic_token_quantile(rgb, 1) if r1.wake_need_mode == "min_global_q_low" else None)
    )
    q2 = (
        float(np.quantile(rgb_int_s2.detach().float().cpu().numpy(), float(r2.wake_rgb_token_quantile)))
        if (r2.wake_need_mode == "min_global_q_low" and rgb_int_s2 is not None)
        else (trainer.get_rgb_intrinsic_token_quantile(rgb, 2) if r2.wake_need_mode == "min_global_q_low" else None)
    )
    q_joint = (0.5 * (float(q1) + float(q2))) if (q1 is not None and q2 is not None) else None
    ev_d = r1.evaluate(
        rgb["summary"],
        d_act.detach().float().mean(0).cpu().numpy(),
        pi_rgb_fused=float(pr),
        p_rgb_int=pr_int,
        p_aux_int=float(pd_int),
        a_aux=float(ad_peer),
        q_rgb_low=q_joint if r1.wake_need_mode == "min_global_q_low" else None,
    )
    ev_t = r2.evaluate(
        rgb["summary"],
        t_act.detach().float().mean(0).cpu().numpy(),
        pi_rgb_fused=float(pr),
        p_rgb_int=pr_int,
        p_aux_int=float(pt_int),
        a_aux=float(at_peer),
        q_rgb_low=q_joint if r2.wake_need_mode == "min_global_q_low" else None,
    )

    d_shell_pi = None
    t_shell_pi = None
    if is_p2f:
        d_toks, d_tok_pi, _ = trainer.select_p2f_tokens(d, 1)
        t_toks, t_tok_pi, _ = trainer.select_p2f_tokens(t, 2)
        kd, kt = len(d_toks), len(t_toks)
        rgb_tok = None
    else:
        if arm["use_dormancy"]:
            kd = trainer.active_k if ev_d.awake else trainer.shell_k
            kt = trainer.active_k if ev_t.awake else trainer.shell_k
            if arm["use_reliability"] and r1.wake_rule == "fault_safe_utility":
                pd = torch.clamp(
                    torch.minimum(pd, torch.as_tensor(ev_d.p_aux_safe, device=pd.device, dtype=pd.dtype)),
                    min=min_eps, max=1.0,
                )
            if arm["use_reliability"] and r2.wake_rule == "fault_safe_utility":
                pt = torch.clamp(
                    torch.minimum(pt, torch.as_tensor(ev_t.p_aux_safe, device=pt.device, dtype=pt.dtype)),
                    min=min_eps, max=1.0,
                )
        else:
            kd = kt = trainer.active_k

        rgb_tok_s1, d_raw_pi, d_tok_pi = trainer.get_token_pi_pair(rgb, d, 1, kd)
        rgb_tok_s2, t_raw_pi, t_tok_pi = trainer.get_token_pi_pair(rgb, t, 2, kt)
        if kd != trainer.active_k:
            d_shell_pi = (
                _scale_aux_vector_into_safety_envelope(d_raw_pi, cap=ev_d.p_aux_safe, min_eps=min_eps)
                if (d_raw_pi is not None and arm["use_dormancy"] and arm["use_reliability"] and r1.wake_rule == "fault_safe_utility")
                else d_raw_pi
            )
        if kt != trainer.active_k:
            t_shell_pi = (
                _scale_aux_vector_into_safety_envelope(t_raw_pi, cap=ev_t.p_aux_safe, min_eps=min_eps)
                if (t_raw_pi is not None and arm["use_dormancy"] and arm["use_reliability"] and r2.wake_rule == "fault_safe_utility")
                else t_raw_pi
            )
        if arm["use_dormancy"] and arm["use_reliability"]:
            if r1.wake_rule == "fault_safe_utility" and d_tok_pi is not None:
                d_tok_pi = _scale_aux_vector_into_safety_envelope(d_tok_pi, cap=ev_d.p_aux_safe, min_eps=min_eps)
            if r2.wake_rule == "fault_safe_utility" and t_tok_pi is not None:
                t_tok_pi = _scale_aux_vector_into_safety_envelope(t_tok_pi, cap=ev_t.p_aux_safe, min_eps=min_eps)
        rgb_tok = 0.5 * (rgb_tok_s1 + rgb_tok_s2) if (rgb_tok_s1 is not None and rgb_tok_s2 is not None) else None
        d_toks = d_act if kd == trainer.active_k else trainer.tokens(d, 1, trainer.shell_k, patch_weights=d_shell_pi)
        t_toks = t_act if kt == trainer.active_k else trainer.tokens(t, 2, trainer.shell_k, patch_weights=t_shell_pi)

    e1 = (d_toks, pd, d_tok_pi) if d_tok_pi is not None else (d_toks, pd)
    e2 = (t_toks, pt, t_tok_pi) if t_tok_pi is not None else (t_toks, pt)
    mode = arm["routing_mode"] if arm["inject_attention"] else "none"
    logits = trainer.backbone.forward_vlm_4choice(
        rgb,
        [e1, e2],
        question,
        pr,
        mode,
        arm["gate_deepstack"],
        bias_cross_stream_visual=arm.get("bias_cross_stream_visual", False),
        pi_rgb_tokens=rgb_tok,
        gate_deepstack_tokenwise=bool(arm.get("gate_deepstack_tokenwise", False) and rgb_tok is not None),
        deepstack_gate_power=float(arm.get("deepstack_gate_power", 1.0)),
    )
    rec = _record(
        arm["name"],
        sync_regime,
        str(depth_row["frame_key"]),
        answer,
        logits,
        len(d_toks) + len(t_toks),
        (pr, pd, pt),
    )
    rgb_desc_dim = int(arm.get("rgb_token_descriptor_dim", 0))
    aux_desc_dim = int(arm.get("aux_token_descriptor_dim", 0))
    dyn_joint = bool(arm["use_dormancy"])
    rec["rgb_token_desc_dim"] = rgb_desc_dim
    rec["aux_token_desc_dim"] = aux_desc_dim
    rec["joint_routing"] = {
        "q_rgb_aggregation_semantics": "two_stage_q25_heuristic_mean" if q_joint is not None else "global_mean",
        "s1": {
            "wake_rule": r1.wake_rule,
            "wake_need_mode": r1.wake_need_mode,
            "wake_reason": "p2f_pruned" if is_p2f else (ev_d.wake_reason if dyn_joint else "fixed_active"),
            "rgb_token_desc_dim": rgb_desc_dim,
            "aux_token_desc_dim": aux_desc_dim,
            "p_rgb_intrinsic": ev_d.p_rgb_intrinsic,
            "q_rgb_stage_own": q1,
            "p_rgb_token_q": ev_d.p_rgb_token_q,
            "p_rgb_effective": ev_d.p_rgb_effective,
            "p_aux_intrinsic": ev_d.p_aux_intrinsic,
            "peer_agreement_aux": ev_d.peer_agreement_aux,
            "a_aux_gated": ev_d.a_aux_gated,
            "p_aux_safe": ev_d.p_aux_safe,
            "utility_score": ev_d.utility_score,
            "surprise": ev_d.surprise_score,
            "wake_threshold": ev_d.wake_threshold,
            "effective_aux_safety_floor": float(r1.aux_safety_floor),
            "selected_tokens": len(d_toks),
            "aux_patch_count": int(len(d["aux_patches"])),
            "rgb_token_pi_intrinsic": (
                [float(v) for v in rgb_int_s1.detach().float().cpu().tolist()] if rgb_int_s1 is not None else None
            ),
            "aux_routed_token_pi": (
                [float(v) for v in d_tok_pi.detach().float().cpu().tolist()] if d_tok_pi is not None else None
            ),
            "aux_shell_patch_pi": (
                [float(v) for v in d_shell_pi.detach().float().cpu().tolist()] if d_shell_pi is not None else None
            ),
        },
        "s2": {
            "wake_rule": r2.wake_rule,
            "wake_need_mode": r2.wake_need_mode,
            "wake_reason": "p2f_pruned" if is_p2f else (ev_t.wake_reason if dyn_joint else "fixed_active"),
            "rgb_token_desc_dim": rgb_desc_dim,
            "aux_token_desc_dim": aux_desc_dim,
            "p_rgb_intrinsic": ev_t.p_rgb_intrinsic,
            "q_rgb_stage_own": q2,
            "p_rgb_token_q": ev_t.p_rgb_token_q,
            "p_rgb_effective": ev_t.p_rgb_effective,
            "p_aux_intrinsic": ev_t.p_aux_intrinsic,
            "peer_agreement_aux": ev_t.peer_agreement_aux,
            "a_aux_gated": ev_t.a_aux_gated,
            "p_aux_safe": ev_t.p_aux_safe,
            "utility_score": ev_t.utility_score,
            "surprise": ev_t.surprise_score,
            "wake_threshold": ev_t.wake_threshold,
            "effective_aux_safety_floor": float(r2.aux_safety_floor),
            "selected_tokens": len(t_toks),
            "aux_patch_count": int(len(t["aux_patches"])),
            "rgb_token_pi_intrinsic": (
                [float(v) for v in rgb_int_s2.detach().float().cpu().tolist()] if rgb_int_s2 is not None else None
            ),
            "aux_routed_token_pi": (
                [float(v) for v in t_tok_pi.detach().float().cpu().tolist()] if t_tok_pi is not None else None
            ),
            "aux_shell_patch_pi": (
                [float(v) for v in t_shell_pi.detach().float().cpu().tolist()] if t_shell_pi is not None else None
            ),
        },
    }
    return rec


def after_training_octosense(trainer, depth, thermal, scorer_masks=None):
    """Evaluate pairwise continual retention + true synchronized same-scene 3-sensor fusion (`3S_sync_*`)."""
    masks = scorer_masks or {1: {}, 2: {}}
    for stage, rows in enumerate((depth, thermal), start=1):
        stage_masks = masks.get(stage, {})
        for row in rows:
            sm = stage_masks.get(str(row["sample_id"]))
            for regime in PAIR_REGIMES:
                yield pair(trainer, row, stage, regime, scorer_mask=sm)
            for exch in ("tokfixed", "tokperm"):
                yield pair(trainer, row, stage, "local_glare", exchange=exch, scorer_mask=sm)
            if stage == 2:
                for regime in SWAP_REGIMES:
                    for swap in ("swap", "fixed", "fixed_swap"):
                        yield pair(trainer, row, 2, regime, exchange=swap, scorer_mask=sm)
    count = len(depth)
    for i, (d_row, t_row) in enumerate(zip(depth, thermal, strict=True)):
        for s_reg in SYNC_3S_REGIMES:
            yield joint_sync(trainer, d_row, t_row, i, count, sync_regime=s_reg)
        if trainer.cfg["method"]["counterfactual_dream"]["track_conflict"]:
            for mismatch in (False, True):
                yield conflict(trainer, thermal, i, mismatch)
