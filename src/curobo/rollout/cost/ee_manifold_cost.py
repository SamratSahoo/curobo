#
# End-effector pose manifold cost (tamp-vla / vae_ee).
#
# Scores how DROID-like a trajopt segment's END-EFFECTOR POSE PATH is, and pulls it toward the
# human manifold. Where vae_manifold_cost works on joint-space [q|v|a|j] and is dominated by
# TIMING, this cost works on the ee_link pose sequence parameterized by ARC LENGTH, so it is
# timing-blind by construction and its gradient can only act on:
#
#   * the SHAPE of the Cartesian path -- the position channels, expressed in a canonical frame
#     anchored on the start->end chord and normalized by chord length, and
#   * the ORIENTATION carried along it -- the tool z- and x-axes in that same frame, which encode
#     how the wrist is held relative to the direction of travel and how it turns getting there.
#
# The two costs are complementary, not redundant: vae_manifold owns WHEN the arm moves, this owns
# WHERE it goes and HOW the wrist is posed. Running both is the intended configuration.
#
# The score is the squared Mahalanobis distance of the segment's fingerprint latent to the DROID
# latent cluster, exactly as in vae_manifold_cost. MINIMIZING it pulls the segment onto the human
# pose manifold. The encoder is trained with a separation hinge against planner trajectories (see
# vae_ee/train.py), so planner segments start far from the DROID mean and the gradient has somewhere
# to go. Without that term a VAE trained on DROID alone puts planner segments at maha^2 6.9 against
# DROID's own 8.6 -- inside the human cluster, leaving this cost nothing to pull on.
#
# UNIT MISMATCH, and what to do about it. The DROID fingerprints are built on whole STROKES --
# gripper event to gripper event -- while this cost scores whatever cuRobo hands it, which under
# cuTAMP is one SUB-SEGMENT of a stroke (motion_solver splits every pick and place into separate
# retract / approach / grasp plan_single calls). A 5 cm constrained retract is not the same kind of
# object as a 27 cm human stroke, and the cost will judge it as though it were. Chord-length
# normalization absorbs much of this -- the shape channels of a short straight move and a long
# straight move look alike, and only log_chord carries the difference -- but it is a real caveat,
# not a solved problem. It goes away entirely once those sub-segments are merged into one trajopt
# problem, which is worth doing on its own merits.
#
# FRAME. The fingerprint is built on cuRobo's ee_link, which for every tiptop robot is
# `grasp_frame`. The training set applies the matching panda_link8 -> grasp_frame transform
# (+0.15 m along the tool axis, +90 deg roll) to DROID's flange poses, so both sides describe the
# same physical point. A robot whose ee_link sits somewhere else needs the checkpoint rebuilt with
# that robot's offset; the values used are recorded in the checkpoint.
#
# Everything -- encoder weights, feature standardization, and the DROID latent mean/precision --
# comes from one self-contained checkpoint: default = tamp-vla/vae_ee/checkpoints/vae_ee.pt,
# resolved relative to this file (override with the VAE_EE_CKPT env var).
#
# Third Party
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

# CuRobo
from curobo.types.base import TensorDeviceType

# Local Folder
from .cost_base import CostBase, CostConfig

# .../tamp-vla/curobo/src/curobo/rollout/cost/ee_manifold_cost.py -> parents[5] == tamp-vla
_REPO_ROOT = Path(__file__).resolve().parents[5]
DEFAULT_EE_MANIFOLD_CKPT = os.environ.get(
    "VAE_EE_CKPT", str(_REPO_ROOT / "vae_ee" / "checkpoints" / "vae_ee.pt")
)

# The fingerprint builder is imported rather than replicated: it is the one piece that MUST agree
# bit-for-bit with what the encoder was trained on, and a copy would drift silently. It is pure
# torch with no lerobot or cuRobo imports precisely so it can be shared this way.
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
try:
    from vae_ee.features import N_FEATURES, apply_tool_offset, ee_features, quat_to_matrix
except ImportError as exc:  # pragma: no cover - configuration error, not a runtime path
    raise ImportError(
        f"ee_manifold_cost needs tamp-vla/vae_ee/features.py (looked under {_REPO_ROOT}). "
        "It is imported, not vendored, so the cost can never drift from the trained encoder."
    ) from exc

_PACK_CACHE = {}


class _EeVAE(nn.Module):
    """Encoder replica of vae_ee.train.EeVAE (decoder omitted -- the cost only encodes).

    Mirrors the training module's layer names so the saved state_dict loads with strict=False
    dropping only the decoder.
    """

    def __init__(self, n_feat: int, d: int, hidden: int = 512):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(n_feat, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, hidden // 2), nn.LayerNorm(hidden // 2), nn.GELU(),
        )
        self.to_lat = nn.Linear(hidden // 2, 2 * d)
        self.d = d

    def encode_mu(self, x: torch.Tensor) -> torch.Tensor:
        return self.to_lat(self.enc(x)).chunk(2, dim=1)[0]


def load_ee_manifold(checkpoint_path: str, tensor_args: TensorDeviceType):
    """Load (and cache) the encoder, feature standardization, and DROID latent mean/precision."""
    key = (checkpoint_path, str(tensor_args.device), str(tensor_args.dtype))
    if key in _PACK_CACHE:
        return _PACK_CACHE[key]

    blob = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if "droid_latent_mean" not in blob:
        raise KeyError(
            f"{checkpoint_path} has no DROID latent stats; rebuild it with vae_ee/train.py "
            "(it bakes them in via droid_latent_stats)."
        )
    n_feat, d = int(blob["n_feat"]), int(blob["latent"])
    if n_feat != N_FEATURES:
        raise ValueError(
            f"{checkpoint_path} was trained on {n_feat}-dim fingerprints but vae_ee/features.py "
            f"now produces {N_FEATURES}. Rebuild the checkpoint."
        )
    model = _EeVAE(n_feat, d, int(blob.get("hidden", 512)))
    missing, unexpected = model.load_state_dict(blob["state_dict"], strict=False)
    if missing:
        raise RuntimeError(f"{checkpoint_path} is missing encoder weights: {missing}")
    model = model.to(device=tensor_args.device, dtype=tensor_args.dtype).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    def _t(x, shape=None):
        t = torch.as_tensor(np.asarray(x), device=tensor_args.device, dtype=tensor_args.dtype)
        return t.view(*shape) if shape is not None else t

    pack = {
        "model": model,
        "feat_mu": _t(blob["feat_mu"], (1, n_feat)),
        "feat_sd": _t(blob["feat_sd"], (1, n_feat)).clamp(min=1e-4),
        "droid_mean": _t(blob["droid_latent_mean"], (1, d)),
        "droid_prec": _t(blob["droid_latent_precision"], (d, d)),
        "tool_offset_z": float(blob.get("tool_offset_z", 0.15)),
        "tool_roll": float(blob.get("tool_roll", np.pi / 2)),
        "droid_maha2_median": float(blob.get("droid_maha2_median", 0.0)),
    }
    _PACK_CACHE[key] = pack
    return pack


def segment_maha2(
    ee_pos: torch.Tensor,
    ee_quat: torch.Tensor,
    pack: dict,
    already_tool_frame: bool = True,
) -> torch.Tensor:
    """[batch, horizon, 3] + [batch, horizon, 4] -> [batch] squared Mahalanobis distance.

    ``already_tool_frame`` is the normal case: cuRobo hands over the ee_link pose, which is the
    grasp frame the checkpoint was built for, so no further offset is applied. Pass False to run
    the flange->tool transform here instead (used by the offline trace helper on raw FK output).
    """
    rot = quat_to_matrix(ee_quat)
    if not already_tool_frame:
        ee_pos, rot = apply_tool_offset(ee_pos, rot, pack["tool_offset_z"], pack["tool_roll"])
    feats = ee_features(ee_pos, rot)                                   # [batch, N_FEATURES]
    x = (feats - pack["feat_mu"]) / pack["feat_sd"]
    dz = pack["model"].encode_mu(x) - pack["droid_mean"]               # [batch, d]
    return (dz @ pack["droid_prec"] * dz).sum(-1)


@dataclass
class EeManifoldCostConfig(CostConfig):
    checkpoint_path: str = DEFAULT_EE_MANIFOLD_CKPT
    # Subtract the DROID population's own median maha^2 and clamp at zero, so a segment that is
    # already as DROID-like as a typical human stroke costs nothing and the optimizer stops
    # pushing. Without this the cost keeps pulling toward the cluster CENTRE, which is a place no
    # real stroke sits -- it would collapse every segment onto the mean human trajectory and
    # destroy exactly the diversity the DROID manifold is supposed to supply.
    slack: bool = True
    # Extra multiplier on the slack threshold (1.0 = the baked DROID median).
    slack_scale: float = 1.0

    def __post_init__(self):
        return super().__post_init__()


class EeManifoldCost(CostBase, EeManifoldCostConfig):
    """Per-segment end-effector pose manifold cost (DROID Mahalanobis distance).

    forward(ee_pos, ee_quat) -> [batch, horizon]. Each segment's pose path is reduced to one
    arc-length fingerprint, encoded to one latent, and scored by squared Mahalanobis distance to
    the DROID cluster; the scalar is spread uniformly over the horizon so the horizon sum equals
    weight * distance and gradients reach every waypoint through the kinematics.
    weight == 0 disables the cost (CostBase).
    """

    def __init__(self, config: Optional[EeManifoldCostConfig] = None):
        if config is not None:
            EeManifoldCostConfig.__init__(self, **vars(config))
        CostBase.__init__(self)
        self._init_post_config()
        self._pack = None  # lazy-loaded on first enabled forward

    def _get_pack(self):
        if self._pack is None:
            self._pack = load_ee_manifold(self.checkpoint_path, self.tensor_args)
        return self._pack

    def forward(self, ee_pos: torch.Tensor, ee_quat: torch.Tensor) -> torch.Tensor:
        # ee_pos: [batch, horizon, 3]; ee_quat: [batch, horizon, 4] (wxyz)
        horizon = ee_pos.shape[1]
        pack = self._get_pack()
        # Same guard as vae_manifold_cost: curobo's clique tensor-step C++ backward asserts the
        # gradient w.r.t. its input is contiguous, and the gather/einsum chain here returns a
        # non-contiguous grad.
        if ee_pos.requires_grad:
            ee_pos.register_hook(lambda g: g.contiguous() if g is not None else g)
        if ee_quat.requires_grad:
            ee_quat.register_hook(lambda g: g.contiguous() if g is not None else g)

        seg = segment_maha2(ee_pos, ee_quat, pack)                     # [batch]
        if self.slack:
            seg = (seg - self.slack_scale * pack["droid_maha2_median"]).clamp(min=0.0)
        # repeat (not expand) -> contiguous cost tensor for the downstream cat_sum / reductions
        return (self.weight * (seg / horizon)).unsqueeze(1).repeat(1, horizon)


# --------------------------------------------------------------------------- #
# offline helper (plan serialization / analysis)                               #
# --------------------------------------------------------------------------- #
def trajectory_pose_trace(
    ee_pos: torch.Tensor,
    ee_quat: torch.Tensor,
    checkpoint_path: str = DEFAULT_EE_MANIFOLD_CKPT,
    already_tool_frame: bool = True,
) -> np.ndarray:
    """Raw (weight-independent) maha^2 for one segment, broadcast over its timesteps.

    Mirrors trajectory_score_trace in vae_manifold_cost so tiptop's serialize_plan can record what
    this cost saw, per trajectory segment, without the weight folded in.
    """
    tensor_args = TensorDeviceType(device=ee_pos.device, dtype=torch.float32)
    pack = load_ee_manifold(checkpoint_path, tensor_args)
    with torch.no_grad():
        p = ee_pos.to(dtype=torch.float32).unsqueeze(0) if ee_pos.dim() == 2 else ee_pos.float()
        q = ee_quat.to(dtype=torch.float32).unsqueeze(0) if ee_quat.dim() == 2 else ee_quat.float()
        val = float(segment_maha2(p, q, pack, already_tool_frame=already_tool_frame)[0])
    return np.full(int(ee_pos.shape[-2]), val, dtype=np.float32)
