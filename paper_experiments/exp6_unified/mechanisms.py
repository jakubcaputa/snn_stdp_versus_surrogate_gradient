"""
Experiment 6 — Mechanism registry for the unified STDP comparison.
===================================================================
A *condition* in Exp 6 is a set of one or more mechanism keys. Every mechanism
is expressed as a set of toggles on a single shared substrate (the working
``stdp_fc_li`` baseline from exp1: ``SimpleSNN_STDP_IP`` with forward-pass
lateral inhibition + ``STDPUpdaterPerSample`` with per-sample k-WTA). Combining
mechanisms = OR-ing their toggles, so single mechanisms *and* combinations fall
out of the same code path.

Two tiers, by how much they have been validated in this repo:

  Tier A — reuse code paths already exercised in exp2 / exp3:
    baseline, ip, thresh, l2, sleep, rstdp, rstdp_neg, noli
  Tier B — NEW mechanisms implemented here; **structurally** correct and
    shape-checked, but not yet validated end-to-end on the cluster. Treat
    their results as experimental until reproduced:
    additive, hetero, structural, bcm, triplet

See README.md for the scientific framing.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np
import torch

# Reuse the verified per-sample STDP machinery + helpers from src.
from models import STDPUpdaterPerSample, clamp_weights  # noqa: E402


# ─────────────────────────────────────────────────────────────────────────────
# Condition specification
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class MechanismSpec:
    """Fully resolved set of toggles for one training condition.

    The runner reads exactly these fields; adding a mechanism means adding a
    base entry in ``BASE_MECHANISMS`` that flips the relevant toggle(s).
    """
    # Competition / architecture
    lateral_inhibition: bool = True       # forward-pass k-WTA (Diehl & Cook)
    wta: bool = True                      # per-sample learning-side WTA (knock-out: 'nowta')
    intrinsic_plasticity: bool = False    # IP: per-neuron threshold homeostasis
    adaptive_threshold: bool = False      # ALIF-style fast threshold (exp3 'thresh')

    # Synaptic normalisation / homeostasis
    norm_type: str = 'L1'                 # 'L1' | 'L2' | 'none' (knock-out: 'nonorm')
    heterosynaptic: bool = False          # subtractive normalisation (NEW)
    sleep: bool = False                   # periodic sleep renormalisation (exp3)

    # Learning rule
    rule: str = 'multiplicative'          # 'multiplicative' | 'additive' | 'triplet' | 'batch_mean'
    ltd_bias: bool = True                 # A_minus > A_plus (knock-out: 'noltd')
    bcm: bool = False                     # BCM sliding-threshold metaplasticity (NEW)

    # Third factor
    three_factor: Optional[str] = None    # None | 'pos' | 'neg' (exp2 R-STDP)

    # Structural plasticity
    structural: bool = False              # prune-and-regrow dead neurons (NEW)

    def merged_with(self, other: 'MechanismSpec') -> 'MechanismSpec':
        """OR-merge another spec's *non-default* toggles into a copy of self.
        String fields (norm_type, rule, three_factor) take the non-default
        value; conflicts are rejected by ``validate``.
        """
        d = {}
        base = MechanismSpec()
        for f in self.__dataclass_fields__:
            sv, ov, dv = getattr(self, f), getattr(other, f), getattr(base, f)
            if ov != dv and sv != dv and ov != sv:
                raise ValueError(f'Conflicting mechanism toggle {f!r}: {sv!r} vs {ov!r}')
            d[f] = ov if ov != dv else sv
        return replace(self, **d)


def build_spec(mech_keys: list[str]) -> MechanismSpec:
    """Compose a single MechanismSpec from a list of base mechanism keys."""
    spec = MechanismSpec()
    for k in mech_keys:
        if k not in BASE_MECHANISMS:
            raise KeyError(f'Unknown mechanism {k!r}. Known: {sorted(BASE_MECHANISMS)}')
        spec = spec.merged_with(BASE_MECHANISMS[k])
    validate(spec)
    return spec


def validate(spec: MechanismSpec) -> None:
    """Reject combinations the runner does not (yet) support cleanly.

    additive / triplet / bcm and the three-factor rule are all *updater-level*
    mechanisms: each swaps in its own ``STDPUpdater`` subclass, so at most one
    may be active. Compatible with the model/norm/epoch-level mechanisms
    (thresh, l2, sleep, ip, hetero, structural).
    """
    updater_level = sum([
        spec.rule != 'multiplicative',     # additive / triplet / batch_mean
        spec.three_factor is not None,     # rstdp
        spec.bcm,                          # bcm
    ])
    if updater_level > 1:
        raise NotImplementedError(
            'At most one updater-level mechanism (additive | triplet | '
            'batch_mean | rstdp | bcm) per condition. Combine these only with '
            'thresh/l2/sleep/ip/hetero/structural and the norm/wta/ltd toggles.')


# ─────────────────────────────────────────────────────────────────────────────
# Base mechanism table — each flips exactly the toggle(s) it owns
# ─────────────────────────────────────────────────────────────────────────────

BASE_MECHANISMS: dict[str, MechanismSpec] = {
    'baseline':   MechanismSpec(),
    # ── Subtractive arm (knock-outs: remove ONE baseline stabiliser) ──
    'noli':       MechanismSpec(lateral_inhibition=False),     # − lateral inhibition
    'nonorm':     MechanismSpec(norm_type='none'),             # − weight normalisation
    'nowta':      MechanismSpec(wta=False),                    # − per-sample WTA (still per-sample)
    'batchmean':  MechanismSpec(rule='batch_mean'),            # − per-sample updates → rank-1 collapse
    'additive':   MechanismSpec(rule='additive'),              # − multiplicative soft bound
    'noltd':      MechanismSpec(ltd_bias=False),               # − LTD bias (A− = A+)
    'naive':      MechanismSpec(lateral_inhibition=False,      # − everything (floor)
                                norm_type='none', rule='batch_mean'),
    # ── Additive arm (augmentations: add ONE mechanism on top of baseline) ──
    'ip':         MechanismSpec(intrinsic_plasticity=True),
    'thresh':     MechanismSpec(adaptive_threshold=True),
    'l2':         MechanismSpec(norm_type='L2'),
    'sleep':      MechanismSpec(sleep=True),
    'rstdp':      MechanismSpec(three_factor='pos'),
    'rstdp_neg':  MechanismSpec(three_factor='neg'),
    'triplet':    MechanismSpec(rule='triplet'),
    'hetero':     MechanismSpec(heterosynaptic=True),
    'structural': MechanismSpec(structural=True),
    'bcm':        MechanismSpec(bcm=True),
}

# Which arm each mechanism belongs to (for arm-separated and combined figures).
# 'baseline' is the shared anchor of both arms.
ARM = {
    'baseline': 'anchor',
    'noli': 'subtractive', 'nonorm': 'subtractive', 'nowta': 'subtractive',
    'batchmean': 'subtractive', 'additive': 'subtractive', 'noltd': 'subtractive',
    'naive': 'subtractive',
    'ip': 'additive', 'thresh': 'additive', 'l2': 'additive', 'sleep': 'additive',
    'rstdp': 'additive', 'rstdp_neg': 'additive', 'triplet': 'additive',
    'hetero': 'additive', 'structural': 'additive', 'bcm': 'additive',
}

# Human-readable labels for figures/tables.
LABELS = {
    'baseline': 'STDP baseline',
    'noli': '−Lateral inhib.', 'nonorm': '−Weight norm', 'nowta': '−WTA',
    'batchmean': '−Per-sample (batch-mean)', 'additive': '−Mult. bound (additive)',
    'noltd': '−LTD bias', 'naive': 'Naive STDP (floor)',
    'ip': '+IP', 'thresh': '+Adaptive thresh.', 'l2': '+L2 scaling', 'sleep': '+Sleep',
    'rstdp': '+R-STDP', 'rstdp_neg': '+R-STDP(−)', 'triplet': 'Triplet STDP',
    'hetero': '+Heterosynaptic', 'structural': '+Structural', 'bcm': '+BCM',
}


def arm_of(mech_keys: list[str]) -> str:
    """Arm of a condition: 'subtractive' if it removes a stabiliser, else
    'additive'; 'anchor' for bare baseline. (Trial conditions are single keys.)"""
    keys = [k for k in mech_keys if k != 'baseline']
    if not keys:
        return 'anchor'
    arms = {ARM.get(k, 'additive') for k in keys}
    return 'subtractive' if 'subtractive' in arms else 'additive'


# ── Condition plans ──
SUBTRACTIVE_CONDITIONS = [
    ['baseline'], ['noli'], ['nonorm'], ['nowta'], ['batchmean'],
    ['additive'], ['noltd'], ['naive'],
]
ADDITIVE_CONDITIONS = [
    ['baseline'], ['ip'], ['thresh'], ['l2'], ['sleep'], ['rstdp'],
    ['rstdp_neg'], ['triplet'], ['hetero'], ['structural'], ['bcm'],
]
# Both arms, de-duplicated (baseline shared) — the trial plan.
SINGLE_CONDITIONS = SUBTRACTIVE_CONDITIONS + [c for c in ADDITIVE_CONDITIONS
                                              if c != ['baseline']]
# 2^3 factorial over the three most promising compatible mechanisms.
FACTORIAL_FACTORS = ['rstdp', 'structural', 'hetero']  # swapped per trial: top-3 compatible


def factorial_conditions(factors: list[str] = None) -> list[list[str]]:
    """All 2^k subsets of the factor list (incl. the empty = baseline)."""
    factors = factors or FACTORIAL_FACTORS
    conds = []
    for mask in range(1 << len(factors)):
        sel = [factors[i] for i in range(len(factors)) if mask & (1 << i)]
        conds.append(sel if sel else ['baseline'])
    return conds


def condition_name(mech_keys: list[str]) -> str:
    """Canonical, filesystem-safe name for a condition."""
    keys = [k for k in mech_keys if k != 'baseline'] or ['baseline']
    return '+'.join(sorted(keys))


def all_conditions() -> list[list[str]]:
    """Full sweep plan: both arms + factorial, de-duplicated by canonical name
    (single source of truth for the SLURM array)."""
    seen, out = set(), []
    for c in SINGLE_CONDITIONS + factorial_conditions():
        n = condition_name(c)
        if n not in seen:
            seen.add(n)
            out.append(c)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# NEW mechanism implementations (Tier B)
# ─────────────────────────────────────────────────────────────────────────────

class STDPUpdaterAdditive(STDPUpdaterPerSample):
    """Additive (non-weight-dependent) STDP. Same traces/WTA as the parent but
    the soft multiplicative bound ``*(w_max - W)`` / ``*(W - w_min)`` is removed.
    The repo notes additive STDP tends to collapse weights (models.py:109) —
    this condition exists precisely to quantify that against the multiplicative
    rule on the *competition-corrected* substrate.
    """

    def apply_stdp_batch(self, x_t, s_t):
        W = self.model.W
        B, H = s_t.shape
        if self.k_wta is not None and self.k_wta < H:
            k = max(1, self.k_wta)
            _, idx = self.post_trace.topk(k, dim=1)
            mask = torch.zeros_like(self.post_trace).scatter_(1, idx, 1.0)
            s_ltp = s_t * mask
        else:
            s_ltp = s_t
        x_eff = getattr(self.model, '_patches_avg', None)
        if x_eff is None:
            x_eff = x_t
        with torch.no_grad():
            W += self.A_plus  * (self.pre_trace.t() @ s_ltp)             / B
            W -= self.A_minus * (x_eff.t()          @ self.post_trace)   / B
            clamp_weights(W, self.w_min, self.w_max)


class STDPUpdaterTriplet(STDPUpdaterPerSample):
    """Triplet STDP (Pfister & Gerstner, 2006), minimal per-sample form.

    Adds a *slow* postsynaptic trace; LTP is scaled by the slow trace at the
    moment of the fast post-spike, giving the frequency dependence the pair
    rule lacks. EXPERIMENTAL — verify against a known curve before reporting.
    """

    def __init__(self, *args, tau_post_slow: float = 100.0,
                 A_plus_triplet: float = 0.008, **kwargs):
        # A_plus_triplet calibrated down from 0.02: with T=10 the slow trace
        # reaches O(T), so the un-scaled triplet LTP was ~10x the pair term and
        # over-potentiated the WTA winners (high dead fraction, acc below
        # baseline in the smoke test). We also divide the slow trace by T in
        # apply_stdp_batch so the triplet term is O(1) relative to the pair term.
        super().__init__(*args, **kwargs)
        self.tau_post_slow = tau_post_slow
        self.A_plus_triplet = A_plus_triplet
        self.post_trace_slow = None

    def init_traces(self, batch_size, input_dim, hidden_size, device):
        super().init_traces(batch_size, input_dim, hidden_size, device)
        self.post_trace_slow = torch.zeros(batch_size, hidden_size, device=device)

    def decay_traces(self, dt=1.0):
        super().decay_traces(dt)
        self.post_trace_slow.mul_(float(np.exp(-dt / self.tau_post_slow)))

    def update_traces_on_spikes(self, x_t, s_t):
        super().update_traces_on_spikes(x_t, s_t)
        self.post_trace_slow += s_t

    def apply_stdp_batch(self, x_t, s_t):
        W = self.model.W
        B, H = s_t.shape
        if self.k_wta is not None and self.k_wta < H:
            k = max(1, self.k_wta)
            _, idx = self.post_trace.topk(k, dim=1)
            mask = torch.zeros_like(self.post_trace).scatter_(1, idx, 1.0)
            s_ltp = s_t * mask
        else:
            s_ltp = s_t
        T_scale = float(self.tau_post_slow)  # normalise slow trace to O(1)
        x_eff = getattr(self.model, '_patches_avg', None)
        if x_eff is None:
            x_eff = x_t
        with torch.no_grad():
            pair = self.A_plus * (self.pre_trace.t() @ s_ltp) / B
            # Triplet term: LTP gated by the (normalised) slow post trace.
            slow = self.post_trace_slow / max(T_scale, 1.0)
            trip = self.A_plus_triplet * (self.pre_trace.t() @ (s_ltp * slow)) / B
            delta_plus  = pair + trip
            delta_minus = self.A_minus * (x_eff.t() @ self.post_trace) / B
            W += delta_plus  * (self.w_max - W)
            W -= delta_minus * (W - self.w_min)
            clamp_weights(W, self.w_min, self.w_max)


def heterosynaptic_normalize(W: torch.Tensor, dim: int = 0,
                             gamma: float = 0.25) -> None:
    """Subtractive (heterosynaptic) normalisation (Miller & MacKay, 1994).
    Conserves each neuron's *summed* input weight: potentiating one synapse
    forces others down. Complements L2 *divisive* scaling — different
    competitive mechanism, different weight-distribution signature.

    ``gamma`` scales how much of the column mean is subtracted per call.
    gamma=1.0 (the naive rule) collapsed the matrix to near-binary in the
    smoke test (92% zeros + a few pinned at the 1.0 ceiling → spurious
    bimodality) because the post-clamp breaks sum-conservation and compounds
    sparsity every batch. gamma=0.25 keeps the competitive pressure without
    the runaway collapse.
    """
    with torch.no_grad():
        W.sub_(gamma * W.mean(dim=dim, keepdim=True))
        clamp_weights(W, 0.0, 1.0)


def regrow_dead_neurons(model, avg_fr: np.ndarray, dead_thresh: float = 1e-4,
                        init_scale: float = 0.3) -> int:
    """Structural plasticity: reinitialise incoming weights of dead neurons.
    Directly targets the dead-neuron failure mode (cf. exp2) without a reward
    signal. Returns the number of neurons regrown. NEW / experimental.
    """
    dead = np.where(avg_fr < dead_thresh)[0]
    if len(dead) == 0:
        return 0
    with torch.no_grad():
        idx = torch.as_tensor(dead, device=model.W.device, dtype=torch.long)
        new_cols = init_scale * torch.rand(model.W.shape[0], len(dead),
                                            device=model.W.device)
        model.W[:, idx] = new_cols
    return int(len(dead))


class STDPUpdaterBCM(STDPUpdaterPerSample):
    """BCM sliding-threshold metaplasticity (Bienenstock-Cooper-Munro, 1982),
    applied as a per-neuron modulation of the *LTD pattern*.

    The first scaffold version decayed each neuron's whole weight column by a
    scalar — which the per-column L1/L2 normalisation in the runner cancels
    exactly (smoke test: bcm weights == baseline weights). The fix: scale the
    LTD term per *post*-neuron by a metaplastic gain derived from a sliding
    threshold θ (EMA of squared activity, persistent across batches). Neurons
    that have been over-active (θ high) depress their inputs more; under-active
    neurons are spared. This shifts *which* synapses shrink — a change in the
    weight pattern that survives column normalisation.
    """

    def __init__(self, *args, bcm_tau: float = 2000.0, theta_ref: float = 0.02,
                 strength: float = 1.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.bcm_alpha = float(np.exp(-1.0 / bcm_tau))
        self.theta_ref = theta_ref
        self.strength = strength
        self.theta = None  # persists across batches once allocated

    def init_traces(self, batch_size, input_dim, hidden_size, device):
        super().init_traces(batch_size, input_dim, hidden_size, device)
        if self.theta is None:
            self.theta = torch.full((hidden_size,), self.theta_ref, device=device)

    def apply_stdp_batch(self, x_t, s_t):
        W = self.model.W
        B, H = s_t.shape
        with torch.no_grad():
            self.theta.mul_(self.bcm_alpha).add_((1 - self.bcm_alpha) * s_t.mean(0) ** 2)
        if self.k_wta is not None and self.k_wta < H:
            k = max(1, self.k_wta)
            _, idx = self.post_trace.topk(k, dim=1)
            mask = torch.zeros_like(self.post_trace).scatter_(1, idx, 1.0)
            s_ltp = s_t * mask
        else:
            s_ltp = s_t
        # Metaplastic per-neuron LTD gain: >1 for over-active, <1 for under-active.
        ltd_gain = (1.0 + self.strength * (self.theta / self.theta_ref - 1.0)).clamp(0.2, 5.0)
        x_eff = getattr(self.model, '_patches_avg', None)
        if x_eff is None:
            x_eff = x_t
        with torch.no_grad():
            delta_plus  = self.A_plus  * (self.pre_trace.t() @ s_ltp) / B
            delta_minus = self.A_minus * (x_eff.t() @ self.post_trace) / B * ltd_gain.unsqueeze(0)
            W += delta_plus  * (self.w_max - W)
            W -= delta_minus * (W - self.w_min)
            clamp_weights(W, self.w_min, self.w_max)
