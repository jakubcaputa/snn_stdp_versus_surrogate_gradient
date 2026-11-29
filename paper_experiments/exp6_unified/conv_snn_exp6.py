"""
Exp6 — Small CNN-STDP substrate.

SmallConvSTDPSNN exposes the same interface as SimpleSNN_STDP_IP so it can be
dropped into the Exp6 training loop without changing the STDP updaters or the
normalization helpers.

Architecture (single convolutional layer + global average pool):

    x_t [B, D=C·H·W]  (flattened Poisson spikes, same as FC substrate)
      → reshape [B, C, H, W]
      → F.unfold(kernel, stride, padding)       → patches [B, K, L]
      → matmul W [K, n_filters]                 → pre [B, n_filters, L]
      → spatial mean over L                     → pre_avg [B, n_filters]
      → IntrinsicPlasticityLIF (per-filter IP)  → spikes [B, n_filters]
      → cache _patches_avg = patches.mean(L)   [B, K]
      → return (spikes [B, n_filters], None)

Key interface attributes / methods (mirror SimpleSNN_STDP_IP):
    model.W                [K, n_filters]  nn.Parameter
    model.lif              IntrinsicPlasticityLIF  (has .v_threshold [n_filters])
    model.patch_dim        K  (read by STDPUpdaterPerSample.init_traces)
    model._patches_avg     [B, K]  (read by updater update/apply methods)
    model.reset()
    model.flush_ip()

CIFAR default: K=3·5·5=75, L=16·16=256, n_filters=64.
"""

import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))

from models import IntrinsicPlasticityLIF, clamp_weights


class SmallConvSTDPSNN(nn.Module):
    """Single conv-layer STDP SNN with per-filter IP and lateral inhibition.

    The conv weights are stored as W [K, n_filters] (input-first) to match
    the FC substrate's [D, H] convention — all STDP updaters, normalization
    helpers, and checkpoint logic work unchanged.
    """

    def __init__(self,
                 in_channels: int,
                 img_h: int,
                 img_w: int,
                 n_filters: int = 64,
                 kernel_size: int = 5,
                 stride: int = 2,
                 padding: int = 2,
                 v_threshold: float = 0.5,
                 target_rate: float = 0.05,
                 eta_ip: float = 0.0,
                 v_th_min: float = 0.2,
                 v_th_max: float = 15.0,
                 lateral_inhibition_k=None):
        super().__init__()

        self.in_channels = in_channels
        self.img_h = img_h
        self.img_w = img_w
        self.n_filters = n_filters
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

        K = in_channels * kernel_size * kernel_size
        self.patch_dim = K  # tells STDPUpdaterPerSample.init_traces to use K not D

        # Conv weights in [K, n_filters] order (= FC [input, hidden])
        self.W = nn.Parameter(torch.rand(K, n_filters) * 0.1)

        # Per-filter IP-LIF — identical class to FC substrate
        self.lif = IntrinsicPlasticityLIF(
            num_neurons=n_filters,
            v_threshold_init=v_threshold,
            tau=2.0,
            target_rate=target_rate,
            eta_ip=eta_ip,
            v_th_min=v_th_min,
            v_th_max=v_th_max,
            lateral_inhibition_k=lateral_inhibition_k,
        )

        H_out = (img_h + 2 * padding - kernel_size) // stride + 1
        W_out = (img_w + 2 * padding - kernel_size) // stride + 1
        self.n_locations = H_out * W_out

        # Cached after each forward; read by STDP updaters instead of raw x_t
        self._patches_avg: torch.Tensor | None = None

    def forward(self, x_t: torch.Tensor):
        """
        x_t : [B, D]  flattened spikes (same input format as FC substrate)
        Returns : (s [B, n_filters], None)
        """
        B = x_t.shape[0]
        x = x_t.view(B, self.in_channels, self.img_h, self.img_w)  # [B, C, H, W]

        # Unfold into local patches: [B, K, L]
        patches = F.unfold(x, kernel_size=self.kernel_size,
                           stride=self.stride, padding=self.padding)

        # Conv via matmul: [B, L, K] @ [K, n_filters] → [B, L, n_filters]
        # Then permute → [B, n_filters, L]
        pre = torch.matmul(patches.transpose(1, 2), self.W).transpose(1, 2)

        # Spatial mean → [B, n_filters] (global average pooling before LIF)
        pre_avg = pre.mean(dim=2)

        # LIF (with optional per-filter IP and lateral inhibition)
        s = self.lif(pre_avg)  # [B, n_filters]
        self.lif.update_thresholds(s)  # accumulate rate for flush_ip()

        # Cache spatially-averaged patches for STDP updaters
        self._patches_avg = patches.mean(dim=2).detach()  # [B, K]

        return s, None

    def reset(self):
        self.lif.reset()
        self._patches_avg = None

    def flush_ip(self):
        self.lif.flush_ip()


# ─────────────────────────────────────────────────────────────────────────────
# Two-layer STDP SNN: Conv-STDP (L1) + FC-STDP (L2)
# ─────────────────────────────────────────────────────────────────────────────

class DeepConvSTDPSNN(nn.Module):
    """Two-layer STDP SNN for Exp6.

    Architecture:
        x_t [B, D=C·H·W]
          → reshape [B, C, H, W]
          → F.unfold(kernel1, stride1, pad1)        patches1 [B, K1, L1]
          → W1 [K1, n1] via matmul, mean over L1    pre1_avg [B, n1]
          → lif1 (IntrinsicPlasticityLIF, n1)       s1 [B, n1]      ← L1 output
          → W  [n1, n2] (FC) via matmul             pre2 [B, n2]
          → lif  (IntrinsicPlasticityLIF, n2)       s2 [B, n2]      ← L2 output
          → return (s2, None)

    CIFAR defaults: K1=3·5·5=75, n1=128, n2=256, representation 256-dim.

    Interface (identical to SimpleSNN_STDP_IP):
        model.W              [n1, n2]    primary STDP weights (FC, L2)
        model.W1             [K1, n1]   conv STDP weights (L1)
        model.lif            IntrinsicPlasticityLIF, n2 neurons
        model.lif1           IntrinsicPlasticityLIF, n1 neurons
        model.patch_dim      n1         tells L2 updater pre_trace is [B, n1]
        model.patch_dim1     K1         for L1 updater pre_trace
        model.n_filters      n2         top-layer output dim
        model.n_filters1     n1         L1 output dim
        model._patches_avg   [B, n1]    L1 spikes = L2 pre-signal (same tensor as s1)
        model._patches_avg1  [B, K1]    image patch averages = L1 pre-signal
        model._l1_spikes     [B, n1]    L1 output spikes
        model.reset(), model.flush_ip()

    Both layers are trained with STDP simultaneously via make_deep_updater().
    Mechanism ablations (BCM, Triplet, etc.) apply only to L2; L1 always uses
    basic multiplicative STDP.
    """

    def __init__(self,
                 in_channels: int,
                 img_h: int,
                 img_w: int,
                 # L1 conv
                 n1: int = 128,
                 kernel1: int = 5,
                 stride1: int = 2,
                 padding1: int = 2,
                 # L2 FC
                 n2: int = 256,
                 # shared LIF / IP params
                 v_threshold: float = 0.5,
                 target_rate: float = 0.05,
                 eta_ip: float = 0.0,
                 v_th_min: float = 0.2,
                 v_th_max: float = 15.0,
                 lateral_inhibition_k=None):   # applied to L2 only
        super().__init__()

        self.in_channels = in_channels
        self.img_h = img_h
        self.img_w = img_w
        self.n_filters1 = n1
        self.n_filters = n2

        # L1 conv weights [K1, n1]
        K1 = in_channels * kernel1 * kernel1
        self.kernel1, self.stride1, self.padding1 = kernel1, stride1, padding1
        self.patch_dim1 = K1
        self.W1 = nn.Parameter(torch.rand(K1, n1) * 0.1)

        # L2 FC weights [n1, n2] — n1 is the L2 pre-signal dimension
        self.patch_dim = n1   # tells updater init_traces to allocate [B, n1] pre_trace
        self.W = nn.Parameter(torch.rand(n1, n2) * 0.1)

        # Per-filter IP-LIF for each layer
        self.lif1 = IntrinsicPlasticityLIF(
            num_neurons=n1, v_threshold_init=v_threshold, tau=2.0,
            target_rate=target_rate, eta_ip=eta_ip,
            v_th_min=v_th_min, v_th_max=v_th_max,
            lateral_inhibition_k=max(1, n1 // 4),    # WTA for L1: 25% winners (wider than L2's 10%)
        )
        self.lif = IntrinsicPlasticityLIF(
            num_neurons=n2, v_threshold_init=v_threshold, tau=2.0,
            target_rate=target_rate, eta_ip=eta_ip,
            v_th_min=v_th_min, v_th_max=v_th_max,
            lateral_inhibition_k=lateral_inhibition_k,  # from spec (can be None)
        )

        # Cached per-forward — read by STDP updaters
        self._patches_avg: torch.Tensor | None = None   # [B, n1] L1 output = L2 pre
        self._patches_avg1: torch.Tensor | None = None  # [B, K1] image patches
        self._l1_spikes: torch.Tensor | None = None     # [B, n1]

    def forward(self, x_t: torch.Tensor):
        """
        x_t : [B, D]  flattened spikes
        Returns : (s2 [B, n2], None)
        """
        B = x_t.shape[0]
        x = x_t.view(B, self.in_channels, self.img_h, self.img_w)

        # L1: conv + spatial mean + LIF
        patches1 = F.unfold(x, kernel_size=self.kernel1,
                            stride=self.stride1, padding=self.padding1)  # [B, K1, L1]
        pre1 = torch.matmul(patches1.transpose(1, 2), self.W1).transpose(1, 2)  # [B, n1, L1]
        s1 = self.lif1(pre1.mean(dim=2))  # [B, n1]
        self.lif1.update_thresholds(s1)

        # L2: FC on L1 output + LIF
        pre2 = s1 @ self.W   # [B, n2]
        s2 = self.lif(pre2)  # [B, n2]
        self.lif.update_thresholds(s2)

        # Cache for STDP updaters
        self._patches_avg1 = patches1.mean(dim=2).detach()  # [B, K1]
        self._l1_spikes = s1.detach()                        # [B, n1]
        self._patches_avg = s1.detach()                      # [B, n1] = L2 pre-signal

        return s2, None

    def reset(self):
        self.lif1.reset()
        self.lif.reset()
        self._patches_avg = self._patches_avg1 = self._l1_spikes = None

    def flush_ip(self):
        self.lif1.flush_ip()
        self.lif.flush_ip()


def make_deep_updater(base_updater):
    """Augment any STDPUpdaterPerSample subclass to also train L1 of DeepConvSTDPSNN.

    Dynamically subclasses the updater so that:
    - L2 (model.W) is updated with the full mechanism (BCM / Triplet / etc.)
    - L1 (model.W1) is always updated with basic multiplicative STDP

    Usage:
        updater = _make_updater(spec, model, config, k_wta)  # normal Exp6 path
        updater = make_deep_updater(updater)                  # upgrade for 2-layer
    """
    BaseClass = type(base_updater)

    class DeepUpdater(BaseClass):
        def init_traces(self, batch_size, input_dim, hidden_size, device):
            super().init_traces(batch_size, input_dim, hidden_size, device)
            self.pre_trace1 = torch.zeros(
                batch_size, self.model.patch_dim1, device=device)
            self.post_trace1 = torch.zeros(
                batch_size, self.model.n_filters1, device=device)

        def decay_traces(self, dt: float = 1.0):
            super().decay_traces(dt)
            alpha_pre  = float(np.exp(-dt / self.tau_pre))
            alpha_post = float(np.exp(-dt / self.tau_post))
            self.pre_trace1.mul_(alpha_pre)
            self.post_trace1.mul_(alpha_post)

        def update_traces_on_spikes(self, x_t, s_t):
            super().update_traces_on_spikes(x_t, s_t)   # L2 (uses _patches_avg = s1)
            p1 = getattr(self.model, '_patches_avg1', None)
            l1 = getattr(self.model, '_l1_spikes', None)
            if p1 is not None:
                self.pre_trace1 += p1
            if l1 is not None:
                self.post_trace1 += l1

        def apply_stdp_batch(self, x_t, s_t):
            super().apply_stdp_batch(x_t, s_t)   # L2 with full mechanism
            self._apply_l1_stdp(s_t.shape[0])    # L1 basic multiplicative

        def _apply_l1_stdp(self, B: int):
            W1 = getattr(self.model, 'W1', None)
            p1 = getattr(self.model, '_patches_avg1', None)
            l1 = getattr(self.model, '_l1_spikes', None)
            if W1 is None or p1 is None or l1 is None:
                return
            with torch.no_grad():
                dplus  = self.A_plus  * (self.pre_trace1.t() @ l1) / B
                dminus = self.A_minus * (p1.t() @ self.post_trace1) / B
                W1 += dplus  * (self.w_max - W1)
                W1 -= dminus * (W1 - self.w_min)
                clamp_weights(W1, self.w_min, self.w_max)

    DeepUpdater.__name__ = f'Deep{BaseClass.__name__}'
    DeepUpdater.__qualname__ = f'Deep{BaseClass.__name__}'

    # Upgrade the existing instance in-place
    base_updater.__class__ = DeepUpdater
    base_updater.pre_trace1 = None
    base_updater.post_trace1 = None
    return base_updater


# ─────────────────────────────────────────────────────────────────────────────
# Local Conv-STDP: per-location LIF firing, no global average pool
# ─────────────────────────────────────────────────────────────────────────────

class LocalConvSTDPSNN(nn.Module):
    """Conv-STDP SNN with per-spatial-location LIF (no global average pool).

    Difference from SmallConvSTDPSNN:
      - LIF fires independently at each of the L spatial locations.
      - STDP updates use per-location (patch, spike) correlations —
        a truly local learning rule with spatially shared weights.

    Two readout modes (spatial_readout flag):
      False (default) — return s.mean(L) [B, n_filters]:
          same dimension as SmallConvSTDPSNN; isolates the effect of
          local vs global STDP updates on weight quality.
      True  — return s.reshape(B, L*n_filters) [B, L*n_filters]:
          preserves full spatial feature maps; much richer representation.

    STDP interface (same as SmallConvSTDPSNN plus two extra caches):
        model.W              [K, n_filters]    shared conv weights
        model.patch_dim      K
        model.n_filters      n_filters
        model.n_locations    L
        model._patches_avg   [B, K]            spatial mean (compat — not used for STDP)
        model._patches_local [B*L, K]          per-location patches  → LocalSTDPUpdater
        model._s_local       [B*L, n_filters]  per-location spikes   → LocalSTDPUpdater
        model.reset(), model.flush_ip()

    CIFAR default (n_filters=64): K=75, L=256, spatial readout = 16 384-dim.
    """

    def __init__(self,
                 in_channels: int,
                 img_h: int,
                 img_w: int,
                 n_filters: int = 64,
                 kernel_size: int = 5,
                 stride: int = 2,
                 padding: int = 2,
                 v_threshold: float = 0.5,
                 target_rate: float = 0.05,
                 eta_ip: float = 0.0,
                 v_th_min: float = 0.2,
                 v_th_max: float = 15.0,
                 lateral_inhibition_k=None,
                 spatial_readout: bool = False,
                 local_update: bool = True):
        super().__init__()

        K = in_channels * kernel_size * kernel_size
        H_out = (img_h + 2 * padding - kernel_size) // stride + 1
        W_out = (img_w + 2 * padding - kernel_size) // stride + 1
        L = H_out * W_out

        self.in_channels = in_channels
        self.img_h = img_h
        self.img_w = img_w
        self.n_filters = n_filters
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.patch_dim = K
        self.n_locations = L
        self.spatial_readout = spatial_readout
        # local_update=False keeps the per-location forward pass but exposes the
        # *spatially averaged* patch to the STDP updater, so the update sees only
        # mean(patch) (x) mean(spike) instead of mean(patch (x) spike). This is the
        # control that separates the architecture effect from the update-rule
        # effect; the caller must then skip make_local_updater().
        self.local_update = local_update

        self.W = nn.Parameter(torch.rand(K, n_filters) * 0.1)
        self.lif = IntrinsicPlasticityLIF(
            num_neurons=n_filters,
            v_threshold_init=v_threshold,
            tau=2.0,
            target_rate=target_rate,
            eta_ip=eta_ip,
            v_th_min=v_th_min,
            v_th_max=v_th_max,
            lateral_inhibition_k=lateral_inhibition_k,
        )

        self._patches_avg: torch.Tensor | None = None    # [B, K]   compat
        self._patches_local: torch.Tensor | None = None  # [B*L, K] for LocalSTDPUpdater
        self._s_local: torch.Tensor | None = None        # [B*L, n_filters]

    def forward(self, x_t: torch.Tensor):
        """
        x_t : [B, D]  flattened Poisson spikes
        Returns : (s [B, n_filters] or [B, L*n_filters], None)
        """
        B = x_t.shape[0]
        x = x_t.view(B, self.in_channels, self.img_h, self.img_w)

        patches = F.unfold(x, kernel_size=self.kernel_size,
                           stride=self.stride, padding=self.padding)  # [B, K, L]

        # Per-location pre-activation: [B, n_filters, L]
        pre = torch.matmul(patches.transpose(1, 2), self.W).transpose(1, 2)

        # LIF fires independently per location: reshape [B*L, n_filters]
        pre_flat = pre.permute(0, 2, 1).reshape(B * self.n_locations, self.n_filters)
        s_flat = self.lif(pre_flat)  # [B*L, n_filters]
        self.lif.update_thresholds(s_flat)

        # Cache for make_local_updater.
        # _patches_avg is set to _patches_local [B*L, K] so that all existing
        # x_eff = getattr(model, '_patches_avg', None) references in every
        # STDPUpdater subclass automatically use per-location patches.
        self._patches_local = patches.permute(0, 2, 1).reshape(
            B * self.n_locations, self.patch_dim).detach()  # [B*L, K]
        self._s_local    = s_flat.detach()
        if self.local_update:
            self._patches_avg = self._patches_local           # [B*L, K]
        else:
            # Averaged-update control: the updater is a plain per-sample updater
            # over B, so it must see [B, K] here and the pooled [B, n_filters]
            # spikes returned below.
            self._patches_avg = patches.mean(dim=2).detach()  # [B, K]

        if self.spatial_readout:
            return s_flat.reshape(B, self.n_locations * self.n_filters), None
        else:
            # Global avg pool: mean over spatial locations → [B, n_filters]
            return s_flat.reshape(B, self.n_locations, self.n_filters).mean(dim=1), None

    def reset(self):
        self.lif.reset()
        self._patches_avg = self._patches_local = self._s_local = None

    def flush_ip(self):
        self.lif.flush_ip()


def make_local_updater(base_updater):
    """Upgrade any STDPUpdater subclass to use per-location STDP for LocalConvSTDPSNN.

    Works via dynamic subclassing (same pattern as make_deep_updater).
    After this call, all mechanism variants — BCM, Triplet, Additive, batchmean,
    R-STDP — operate correctly on per-location (B*L) patches and spikes.

    How it works:
      1. init_traces: allocates [B*L, K] and [B*L, n_filters] traces.
      2. update_traces_on_spikes: reads model._patches_local [B*L, K] and
         model._s_local [B*L, n_filters] instead of the raw x_t / s_t args.
      3. apply_stdp_batch: passes model._s_local as s_t to the parent.
         Because model._patches_avg == model._patches_local (set in forward),
         x_eff in every parent apply_stdp_batch automatically resolves to
         per-location patches. The parent deduces B = B*L from s_t.shape,
         so all division and matmul dimensions are correct.
      4. apply_3factor (R-STDP): broadcasts per-sample reward [B] → [B*L]
         and calls super(), which now uses B*L for normalization.

    Usage:
        updater = _make_updater(spec, model, config, k_wta=None)
        updater = make_local_updater(updater)
    """
    BaseClass = type(base_updater)

    class LocalUpdater(BaseClass):

        def init_traces(self, batch_size, input_dim, hidden_size, device):
            # Call parent first to detect trace dimensionality (1D vs 2D).
            # STDPUpdater (batchmean) uses 1D [K] and [H] traces.
            # STDPUpdaterPerSample (and subclasses) use 2D [B, K] and [B, H].
            super().init_traces(batch_size, input_dim, hidden_size, device)
            L   = self.model.n_locations
            K   = self.model.patch_dim
            n_f = self.model.n_filters
            BL  = batch_size * L
            self._BL = BL

            if self.pre_trace.dim() == 2:
                # Per-sample style → upgrade to [B*L, K] and [B*L, n_f]
                self._local_per_sample = True
                self.pre_trace  = torch.zeros(BL, K,   device=device)
                self.post_trace = torch.zeros(BL, n_f, device=device)
                if hasattr(self, 'post_trace_slow') and \
                        self.post_trace_slow is not None:
                    self.post_trace_slow = torch.zeros(BL, n_f, device=device)
            else:
                # Batch-mean style (STDPUpdater) → keep 1D but use K / n_f dims
                self._local_per_sample = False
                self.pre_trace  = torch.zeros(K,   device=device)
                self.post_trace = torch.zeros(n_f, device=device)

        def update_traces_on_spikes(self, x_t, s_t):
            p = getattr(self.model, '_patches_local', None)
            s = getattr(self.model, '_s_local', None)
            if self._local_per_sample:
                # [B*L, K] / [B*L, n_f] — direct accumulation per location
                if p is not None: self.pre_trace  += p
                if s is not None: self.post_trace += s
                if hasattr(self, 'post_trace_slow') and \
                        self.post_trace_slow is not None:
                    if s is not None: self.post_trace_slow += s
            else:
                # 1D batch-mean: sum over B*L and normalise
                BL = self._BL
                if p is not None: self.pre_trace  += p.sum(0) / BL
                if s is not None: self.post_trace += s.sum(0) / BL

        def apply_stdp_batch(self, x_t, s_t):
            # _patches_avg == _patches_local (set in LocalConvSTDPSNN.forward),
            # so x_eff in every parent apply_stdp_batch automatically resolves
            # to per-location patches.
            # Pass _s_local as s_t:
            #   per-sample parent: deduces B = B*L from s_t.shape ✓
            #   batch-mean parent: takes s_t.mean(0) → [n_f] ✓
            s_local = getattr(self.model, '_s_local', None)
            super().apply_stdp_batch(x_t, s_local if s_local is not None else s_t)

        def apply_3factor(self, reward):
            # Broadcast per-sample reward [B] → [B*L] for per-sample updaters.
            # Batch-mean updater doesn't use per-sample reward — no-op there.
            if not self._local_per_sample:
                return
            if not isinstance(reward, torch.Tensor) or reward.shape[0] == self._BL:
                super().apply_3factor(reward)
                return
            L  = self.model.n_locations
            B  = self._BL // L
            reward_local = reward.unsqueeze(1).expand(B, L).reshape(self._BL)
            super().apply_3factor(reward_local)

    LocalUpdater.__name__    = f'Local{BaseClass.__name__}'
    LocalUpdater.__qualname__ = f'Local{BaseClass.__name__}'

    base_updater.__class__ = LocalUpdater
    base_updater._BL       = 0
    return base_updater


# ─────────────────────────────────────────────────────────────────────────────
# Systematic multi-layer local STDP study (Priority 4)
#
# Three new model classes + one purpose-built updater:
#
#   DeepLocalFCSNN    — L1 LocalConv (per-location) + L2 FC (standard STDP)
#   LocalConv2SNN     — L1 LocalConv + L2 LocalConv (both per-location)
#   LocalConv2FCSNN   — L1 LocalConv + L2 LocalConv + L3 FC
#   MultiLayerSTDPUpdater — multiplicative STDP for all three model types
#
# Sequential training is controlled via updater.train_mode:
#   'all'     — update all layers every batch (simultaneous)
#   'l1_only' — update only L1 (sequential phase 1)
#   'l2_only' — update only L2 (sequential phase 2)
#   'l3_only' — update only L3 (sequential phase 3, 3L model only)
#
# The runner sets updater.train_mode at the start of each epoch.
# ─────────────────────────────────────────────────────────────────────────────


class DeepLocalFCSNN(nn.Module):
    """Two-layer STDP SNN: per-location LocalConv (L1) + standard FC (L2).

    L1 fires at every spatial location independently (same as LocalConvSTDPSNN).
    L2 receives the global-average-pooled L1 output and fires with per-sample STDP.

    Interface (compatible with run_one helpers):
        model.W1  [K1, n1]   L1 conv weights
        model.W   [n1, n2]   L2 FC weights  (named W for run_one compat)
        model.patch_dim1 = K1
        model.n_filters1 = n1
        model.n_locations1 = L1
        model.n_filters  = n2
        model.lif1, model.lif

    Caches set in forward():
        _patches_local1  [B*L1, K1]  L1 per-location image patches
        _s_local1        [B*L1, n1]  L1 per-location spikes
        _l1_gap          [B, n1]     L1 global avg pool output
        _l2_spikes       [B, n2]     L2 output spikes
    """

    def __init__(self, in_channels: int, img_h: int, img_w: int,
                 n1: int = 64, n2: int = 256,
                 kernel1: int = 5, stride1: int = 2, padding1: int = 2,
                 v_threshold: float = 0.5, target_rate: float = 0.05,
                 eta_ip: float = 0.0, v_th_min: float = 0.2, v_th_max: float = 15.0,
                 lateral_inhibition_k=None):
        super().__init__()

        K1 = in_channels * kernel1 * kernel1
        H_out = (img_h + 2 * padding1 - kernel1) // stride1 + 1
        W_out = (img_w + 2 * padding1 - kernel1) // stride1 + 1

        self.in_channels  = in_channels
        self.img_h, self.img_w = img_h, img_w
        self.kernel1, self.stride1, self.padding1 = kernel1, stride1, padding1
        self.patch_dim1   = K1
        self.n_filters1   = n1
        self.n_locations1 = H_out * W_out
        self.n_filters    = n2

        self.W1 = nn.Parameter(torch.rand(K1, n1) * 0.1)
        self.W  = nn.Parameter(torch.rand(n1, n2) * 0.1)

        self.lif1 = IntrinsicPlasticityLIF(
            num_neurons=n1, v_threshold_init=v_threshold, tau=2.0,
            target_rate=target_rate, eta_ip=eta_ip,
            v_th_min=v_th_min, v_th_max=v_th_max,
            lateral_inhibition_k=max(1, n1 // 4),
        )
        self.lif = IntrinsicPlasticityLIF(
            num_neurons=n2, v_threshold_init=v_threshold, tau=2.0,
            target_rate=target_rate, eta_ip=eta_ip,
            v_th_min=v_th_min, v_th_max=v_th_max,
            lateral_inhibition_k=lateral_inhibition_k,
        )

        self._patches_local1: torch.Tensor | None = None
        self._s_local1:       torch.Tensor | None = None
        self._l1_gap:         torch.Tensor | None = None
        self._l2_spikes:      torch.Tensor | None = None

    def forward(self, x_t: torch.Tensor):
        B = x_t.shape[0]
        x = x_t.view(B, self.in_channels, self.img_h, self.img_w)

        # L1: unfold → per-location LIF
        patches1 = F.unfold(x, kernel_size=self.kernel1,
                            stride=self.stride1, padding=self.padding1)  # [B, K1, L1]
        pre1 = torch.matmul(patches1.transpose(1, 2), self.W1).transpose(1, 2)  # [B, n1, L1]
        pre1_flat = pre1.permute(0, 2, 1).reshape(B * self.n_locations1, self.n_filters1)
        s1_flat = self.lif1(pre1_flat)  # [B*L1, n1]
        self.lif1.update_thresholds(s1_flat)

        # Global avg pool → L2 input
        s1_gap = s1_flat.reshape(B, self.n_locations1, self.n_filters1).mean(dim=1)  # [B, n1]

        # L2: FC STDP
        s2 = self.lif(s1_gap @ self.W)  # [B, n2]
        self.lif.update_thresholds(s2)

        # Cache for MultiLayerSTDPUpdater
        self._patches_local1 = patches1.permute(0, 2, 1).reshape(
            B * self.n_locations1, self.patch_dim1).detach()
        self._s_local1  = s1_flat.detach()
        self._l1_gap    = s1_gap.detach()
        self._l2_spikes = s2.detach()

        return s2, None

    def reset(self):
        self.lif1.reset(); self.lif.reset()
        self._patches_local1 = self._s_local1 = self._l1_gap = self._l2_spikes = None

    def flush_ip(self):
        self.lif1.flush_ip(); self.lif.flush_ip()


class LocalConv2SNN(nn.Module):
    """Two-layer SNN: both layers use per-location local STDP.

    L1: LocalConv (5×5, stride=2) on raw input images.
    L2: LocalConv (3×3, stride=1, same padding) on L1 spatial feature maps.
    Readout: global avg pool of L2 → [B, n2].

    CIFAR defaults: K1=75, L1=256 (16×16), K2=n1·9, L2=256 (16×16), n2=128.

    Interface:
        model.W1  [K1, n1]   L1 conv weights
        model.W   [K2, n2]   L2 conv weights  (named W for compat)
        model.patch_dim1 = K1;   model.patch_dim = K2
        model.n_filters1 = n1;   model.n_filters = n2
        model.n_locations1 = L1; model.n_locations = L2
        model.lif1, model.lif

    Caches:
        _patches_local1  [B*L1, K1]   L1 per-location image patches
        _s_local1        [B*L1, n1]   L1 per-location spikes
        _patches_local   [B*L2, K2]   L2 per-location patches of L1 output
        _s_local         [B*L2, n2]   L2 per-location spikes
        _l2_gap          [B, n2]      L2 GAP output (readout + L3 pre-signal)
    """

    def __init__(self, in_channels: int, img_h: int, img_w: int,
                 n1: int = 64, n2: int = 128,
                 kernel1: int = 5, stride1: int = 2, padding1: int = 2,
                 kernel2: int = 3, stride2: int = 1, padding2: int = 1,
                 v_threshold: float = 0.5, target_rate: float = 0.05,
                 eta_ip: float = 0.0, v_th_min: float = 0.2, v_th_max: float = 15.0,
                 lateral_inhibition_k=None):
        super().__init__()

        K1   = in_channels * kernel1 * kernel1
        H1   = (img_h  + 2 * padding1 - kernel1) // stride1 + 1
        W1s  = (img_w  + 2 * padding1 - kernel1) // stride1 + 1
        L1   = H1 * W1s

        K2   = n1 * kernel2 * kernel2
        H2   = (H1  + 2 * padding2 - kernel2) // stride2 + 1
        W2s  = (W1s + 2 * padding2 - kernel2) // stride2 + 1
        L2   = H2 * W2s

        self.in_channels  = in_channels
        self.img_h, self.img_w = img_h, img_w
        self.kernel1, self.stride1, self.padding1 = kernel1, stride1, padding1
        self.kernel2, self.stride2, self.padding2 = kernel2, stride2, padding2
        self.H1, self.W1s = H1, W1s   # needed to reshape L1 output for L2 unfold

        self.patch_dim1   = K1;  self.patch_dim   = K2
        self.n_filters1   = n1;  self.n_filters   = n2
        self.n_locations1 = L1;  self.n_locations = L2

        self.W1 = nn.Parameter(torch.rand(K1, n1) * 0.1)
        self.W  = nn.Parameter(torch.rand(K2, n2) * 0.1)

        self.lif1 = IntrinsicPlasticityLIF(
            num_neurons=n1, v_threshold_init=v_threshold, tau=2.0,
            target_rate=target_rate, eta_ip=eta_ip,
            v_th_min=v_th_min, v_th_max=v_th_max,
            lateral_inhibition_k=max(1, n1 // 4),
        )
        self.lif = IntrinsicPlasticityLIF(
            num_neurons=n2, v_threshold_init=v_threshold, tau=2.0,
            target_rate=target_rate, eta_ip=eta_ip,
            v_th_min=v_th_min, v_th_max=v_th_max,
            lateral_inhibition_k=lateral_inhibition_k,
        )

        self._patches_local1: torch.Tensor | None = None
        self._s_local1:       torch.Tensor | None = None
        self._patches_local:  torch.Tensor | None = None
        self._s_local:        torch.Tensor | None = None
        self._l2_gap:         torch.Tensor | None = None

    def forward(self, x_t: torch.Tensor):
        B = x_t.shape[0]
        x = x_t.view(B, self.in_channels, self.img_h, self.img_w)

        # ── L1 ───────────────────────────────────────────────────────────────
        patches1 = F.unfold(x, kernel_size=self.kernel1,
                            stride=self.stride1, padding=self.padding1)  # [B, K1, L1]
        pre1 = torch.matmul(patches1.transpose(1, 2), self.W1).transpose(1, 2)
        s1_flat = self.lif1(pre1.permute(0, 2, 1).reshape(B * self.n_locations1, self.n_filters1))
        self.lif1.update_thresholds(s1_flat)

        # Reshape L1 spatial output for L2 unfold: [B, n1, H1, W1]
        s1_map = (s1_flat.reshape(B, self.n_locations1, self.n_filters1)
                  .reshape(B, self.H1, self.W1s, self.n_filters1)
                  .permute(0, 3, 1, 2).contiguous())

        # ── L2 ───────────────────────────────────────────────────────────────
        patches2 = F.unfold(s1_map, kernel_size=self.kernel2,
                            stride=self.stride2, padding=self.padding2)  # [B, K2, L2]
        pre2 = torch.matmul(patches2.transpose(1, 2), self.W).transpose(1, 2)
        s2_flat = self.lif(pre2.permute(0, 2, 1).reshape(B * self.n_locations, self.n_filters))
        self.lif.update_thresholds(s2_flat)

        s2_gap = s2_flat.reshape(B, self.n_locations, self.n_filters).mean(dim=1)  # [B, n2]

        # ── Cache ─────────────────────────────────────────────────────────────
        self._patches_local1 = patches1.permute(0, 2, 1).reshape(
            B * self.n_locations1, self.patch_dim1).detach()
        self._s_local1      = s1_flat.detach()
        self._patches_local = patches2.permute(0, 2, 1).reshape(
            B * self.n_locations, self.patch_dim).detach()
        self._s_local       = s2_flat.detach()
        self._l2_gap        = s2_gap.detach()

        return s2_gap, None

    def reset(self):
        self.lif1.reset(); self.lif.reset()
        self._patches_local1 = self._s_local1 = None
        self._patches_local  = self._s_local  = self._l2_gap = None

    def flush_ip(self):
        self.lif1.flush_ip(); self.lif.flush_ip()


class LocalConv2FCSNN(nn.Module):
    """Three-layer STDP SNN: LocalConv (L1) + LocalConv (L2) + FC (L3).

    L1 and L2 use per-location local STDP (as in LocalConv2SNN).
    L3 receives the global-average-pooled L2 output and fires with standard STDP.

    Interface:
        model.W1  [K1, n1]   L1 conv weights
        model.W2  [K2, n2]   L2 conv weights
        model.W   [n2, n3]   L3 FC weights   (named W for run_one compat)
        model.patch_dim1 = K1;   model.patch_dim = K2
        model.n_filters1 = n1;   model.n_filters2 = n2;  model.n_filters = n3
        model.n_locations1 = L1; model.n_locations = L2
        model.lif1, model.lif2, model.lif

    Caches:
        _patches_local1  [B*L1, K1]
        _s_local1        [B*L1, n1]
        _patches_local   [B*L2, K2]
        _s_local         [B*L2, n2]
        _l2_gap          [B, n2]     L2 GAP = L3 pre-signal
        _l3_spikes       [B, n3]     L3 output
    """

    def __init__(self, in_channels: int, img_h: int, img_w: int,
                 n1: int = 64, n2: int = 128, n3: int = 256,
                 kernel1: int = 5, stride1: int = 2, padding1: int = 2,
                 kernel2: int = 3, stride2: int = 1, padding2: int = 1,
                 v_threshold: float = 0.5, target_rate: float = 0.05,
                 eta_ip: float = 0.0, v_th_min: float = 0.2, v_th_max: float = 15.0,
                 lateral_inhibition_k=None):
        super().__init__()

        K1  = in_channels * kernel1 * kernel1
        H1  = (img_h + 2 * padding1 - kernel1) // stride1 + 1
        W1s = (img_w + 2 * padding1 - kernel1) // stride1 + 1
        L1  = H1 * W1s

        K2  = n1 * kernel2 * kernel2
        H2  = (H1  + 2 * padding2 - kernel2) // stride2 + 1
        W2s = (W1s + 2 * padding2 - kernel2) // stride2 + 1
        L2  = H2 * W2s

        self.in_channels  = in_channels
        self.img_h, self.img_w = img_h, img_w
        self.kernel1, self.stride1, self.padding1 = kernel1, stride1, padding1
        self.kernel2, self.stride2, self.padding2 = kernel2, stride2, padding2
        self.H1, self.W1s = H1, W1s

        self.patch_dim1   = K1;  self.patch_dim   = K2
        self.n_filters1   = n1;  self.n_filters2  = n2;  self.n_filters = n3
        self.n_locations1 = L1;  self.n_locations = L2

        self.W1 = nn.Parameter(torch.rand(K1, n1) * 0.1)
        self.W2 = nn.Parameter(torch.rand(K2, n2) * 0.1)
        self.W  = nn.Parameter(torch.rand(n2, n3) * 0.1)

        li_k_fc = lateral_inhibition_k  # used for L3 (top FC layer)
        self.lif1 = IntrinsicPlasticityLIF(
            num_neurons=n1, v_threshold_init=v_threshold, tau=2.0,
            target_rate=target_rate, eta_ip=eta_ip,
            v_th_min=v_th_min, v_th_max=v_th_max,
            lateral_inhibition_k=max(1, n1 // 4),
        )
        self.lif2 = IntrinsicPlasticityLIF(
            num_neurons=n2, v_threshold_init=v_threshold, tau=2.0,
            target_rate=target_rate, eta_ip=eta_ip,
            v_th_min=v_th_min, v_th_max=v_th_max,
            lateral_inhibition_k=max(1, n2 // 4),
        )
        self.lif = IntrinsicPlasticityLIF(
            num_neurons=n3, v_threshold_init=v_threshold, tau=2.0,
            target_rate=target_rate, eta_ip=eta_ip,
            v_th_min=v_th_min, v_th_max=v_th_max,
            lateral_inhibition_k=li_k_fc,
        )

        self._patches_local1: torch.Tensor | None = None
        self._s_local1:       torch.Tensor | None = None
        self._patches_local:  torch.Tensor | None = None
        self._s_local:        torch.Tensor | None = None
        self._l2_gap:         torch.Tensor | None = None
        self._l3_spikes:      torch.Tensor | None = None

    def forward(self, x_t: torch.Tensor):
        B = x_t.shape[0]
        x = x_t.view(B, self.in_channels, self.img_h, self.img_w)

        # ── L1 ───────────────────────────────────────────────────────────────
        patches1 = F.unfold(x, kernel_size=self.kernel1,
                            stride=self.stride1, padding=self.padding1)
        pre1 = torch.matmul(patches1.transpose(1, 2), self.W1).transpose(1, 2)
        s1_flat = self.lif1(pre1.permute(0, 2, 1).reshape(B * self.n_locations1, self.n_filters1))
        self.lif1.update_thresholds(s1_flat)

        s1_map = (s1_flat.reshape(B, self.n_locations1, self.n_filters1)
                  .reshape(B, self.H1, self.W1s, self.n_filters1)
                  .permute(0, 3, 1, 2).contiguous())

        # ── L2 ───────────────────────────────────────────────────────────────
        patches2 = F.unfold(s1_map, kernel_size=self.kernel2,
                            stride=self.stride2, padding=self.padding2)
        pre2 = torch.matmul(patches2.transpose(1, 2), self.W2).transpose(1, 2)
        s2_flat = self.lif2(pre2.permute(0, 2, 1).reshape(B * self.n_locations, self.n_filters2))
        self.lif2.update_thresholds(s2_flat)

        s2_gap = s2_flat.reshape(B, self.n_locations, self.n_filters2).mean(dim=1)  # [B, n2]

        # ── L3 FC ─────────────────────────────────────────────────────────────
        s3 = self.lif(s2_gap @ self.W)  # [B, n3]
        self.lif.update_thresholds(s3)

        # ── Cache ─────────────────────────────────────────────────────────────
        self._patches_local1 = patches1.permute(0, 2, 1).reshape(
            B * self.n_locations1, self.patch_dim1).detach()
        self._s_local1      = s1_flat.detach()
        self._patches_local = patches2.permute(0, 2, 1).reshape(
            B * self.n_locations, self.patch_dim).detach()
        self._s_local       = s2_flat.detach()
        self._l2_gap        = s2_gap.detach()
        self._l3_spikes     = s3.detach()

        return s3, None

    def reset(self):
        self.lif1.reset(); self.lif2.reset(); self.lif.reset()
        self._patches_local1 = self._s_local1 = None
        self._patches_local  = self._s_local  = None
        self._l2_gap = self._l3_spikes = None

    def flush_ip(self):
        self.lif1.flush_ip(); self.lif2.flush_ip(); self.lif.flush_ip()


# ─────────────────────────────────────────────────────────────────────────────
# Multiplicative STDP updater for multi-layer local STDP models
# ─────────────────────────────────────────────────────────────────────────────

class MultiLayerSTDPUpdater:
    """Multiplicative STDP updater for multi-layer local STDP models.

    Detects model type automatically from attribute presence:
        DeepLocalFCSNN   — has n_locations1, no n_locations, no W2
        LocalConv2SNN    — has n_locations1, n_locations, no W2
        LocalConv2FCSNN  — has n_locations1, n_locations, W2

    Sequential training: set updater.train_mode before each epoch.
        'all'     — all layers train every batch
        'l1_only' — only L1 STDP applied
        'l2_only' — only L2 STDP applied
        'l3_only' — only L3 STDP applied (LocalConv2FCSNN only)
    """

    def __init__(self, model, A_plus: float = 0.01, A_minus: float = 0.012,
                 tau_pre: float = 20.0, tau_post: float = 20.0,
                 w_min: float = 0.0, w_max: float = 1.0):
        self.model    = model
        self.A_plus   = A_plus
        self.A_minus  = A_minus
        self.tau_pre  = tau_pre
        self.tau_post = tau_post
        self.w_min    = w_min
        self.w_max    = w_max
        self.train_mode = 'all'

        # Trace tensors — allocated in init_traces
        self.pre1 = self.post1 = None
        self.pre2 = self.post2 = None
        self.pre3 = self.post3 = None
        self._BL1 = self._BL2 = 0
        self._has_l2_local = False
        self._has_l3       = False

    def init_traces(self, batch_size: int, input_dim: int, hidden_size: int,
                    device: torch.device):
        m = self.model
        B = batch_size

        # Architecture detection (stable across calls)
        self._has_l2_local = hasattr(m, 'n_locations')
        self._has_l3       = hasattr(m, 'W2')

        # L1: per-location traces [B*L1, K1] and [B*L1, n1]
        L1, K1, n1 = m.n_locations1, m.patch_dim1, m.n_filters1
        self._BL1 = B * L1
        self.pre1  = torch.zeros(self._BL1, K1, device=device)
        self.post1 = torch.zeros(self._BL1, n1, device=device)

        # L2 traces
        if self._has_l2_local:
            L2 = m.n_locations
            K2 = m.patch_dim
            n2 = getattr(m, 'n_filters2', m.n_filters)  # n_filters2 for 3L; n_filters for 2L-conv
            self._BL2 = B * L2
            self.pre2  = torch.zeros(self._BL2, K2, device=device)
            self.post2 = torch.zeros(self._BL2, n2, device=device)
        else:
            # L2 is FC: pre-trace = L1 GAP [B, n1], post-trace = [B, n2]
            n2 = m.n_filters
            self._BL2 = B
            self.pre2  = torch.zeros(B, n1, device=device)
            self.post2 = torch.zeros(B, n2, device=device)

        # L3 traces (LocalConv2FCSNN only)
        if self._has_l3:
            n2_fc = m.n_filters2
            n3    = m.n_filters
            self.pre3  = torch.zeros(B, n2_fc, device=device)
            self.post3 = torch.zeros(B, n3,    device=device)
        else:
            self.pre3 = self.post3 = None

    def decay_traces(self, dt: float = 1.0):
        ap = float(np.exp(-dt / self.tau_pre))
        aq = float(np.exp(-dt / self.tau_post))
        for tr, alpha in [(self.pre1, ap), (self.post1, aq),
                          (self.pre2, ap), (self.post2, aq),
                          (self.pre3, ap), (self.post3, aq)]:
            if tr is not None:
                tr.mul_(alpha)

    def update_traces_on_spikes(self, x_t, s_t):
        m = self.model

        p1 = getattr(m, '_patches_local1', None)
        s1 = getattr(m, '_s_local1',       None)
        if p1 is not None and self.pre1  is not None: self.pre1  += p1
        if s1 is not None and self.post1 is not None: self.post1 += s1

        if self._has_l2_local:
            p2 = getattr(m, '_patches_local', None)
            s2 = getattr(m, '_s_local',       None)
        else:
            p2 = getattr(m, '_l1_gap',    None)
            s2 = getattr(m, '_l2_spikes', None)
        if p2 is not None and self.pre2  is not None: self.pre2  += p2
        if s2 is not None and self.post2 is not None: self.post2 += s2

        if self._has_l3:
            p3 = getattr(m, '_l2_gap',    None)
            s3 = getattr(m, '_l3_spikes', None)
            if p3 is not None and self.pre3  is not None: self.pre3  += p3
            if s3 is not None and self.post3 is not None: self.post3 += s3

    def apply_stdp_batch(self, x_t, s_t):
        m  = self.model
        tm = self.train_mode
        B  = x_t.shape[0]

        if tm in ('all', 'l1_only'):
            self._update(m.W1,
                         self.pre1,  self.post1,
                         getattr(m, '_patches_local1', None),
                         getattr(m, '_s_local1',       None),
                         self._BL1)

        if tm in ('all', 'l2_only'):
            W_l2 = getattr(m, 'W2', None) if self._has_l3 else m.W
            if self._has_l2_local:
                self._update(W_l2,
                             self.pre2,  self.post2,
                             getattr(m, '_patches_local', None),
                             getattr(m, '_s_local',       None),
                             self._BL2)
            else:
                self._update(m.W,
                             self.pre2,  self.post2,
                             getattr(m, '_l1_gap',    None),
                             getattr(m, '_l2_spikes', None),
                             B)

        if tm in ('all', 'l3_only') and self._has_l3:
            self._update(m.W,
                         self.pre3,  self.post3,
                         getattr(m, '_l2_gap',    None),
                         getattr(m, '_l3_spikes', None),
                         B)

    def _update(self, W, pre_trace, post_trace, x_curr, s_curr, N: int):
        if any(v is None for v in (W, pre_trace, post_trace, x_curr, s_curr)):
            return
        with torch.no_grad():
            dplus  = self.A_plus  * (pre_trace.t() @ s_curr) / N
            dminus = self.A_minus * (x_curr.t()   @ post_trace) / N
            W += dplus  * (self.w_max - W)
            W -= dminus * (W - self.w_min)
            clamp_weights(W, self.w_min, self.w_max)

    def apply_3factor(self, reward):
        pass  # multi-layer R-STDP is future work
