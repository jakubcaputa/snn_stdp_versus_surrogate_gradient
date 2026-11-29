"""
Experiment 7 — Surrogate Gradient SNN Models
=============================================
SG-compatible versions of the same architectures tested in exp6 (STDP).
Uses SpikingJelly's ATan surrogate for backprop-compatible training.

Architectures:
  SGFC          — FC-400: Linear(D, 400) → LIF → Linear(400, n_classes)
  SGConvLocal   — LocalConv: Conv2d(C, n_filters, 5, s=2) → LIF → GAP → Linear
  SGConv2Local  — 2L-Conv: Conv2d(64) → LIF → Conv2d(128) → LIF → GAP → Linear
                   (tests multi-layer credit assignment; directly contrasts Finding 16)

All models expose:
  forward(x_seq) → logits [B, n_classes]      (for training with CE loss)
  get_representation(x_seq) → rates [B, H]    (for LR-readout eval, same as STDP)

Input conventions:
  FC models:   x_seq [T, B, D]         (flattened)
  Conv models: x_seq [T, B, C, H, W]   (spatial)
"""

import torch
import torch.nn as nn
from spikingjelly.activation_based import neuron, surrogate, functional

TAU = 2.0
V_THRESHOLD = 1.0


def _lif(tau=TAU, v_threshold=V_THRESHOLD):
    return neuron.LIFNode(tau=tau, v_threshold=v_threshold,
                          surrogate_function=surrogate.ATan(),
                          detach_reset=True)


class SGFC(nn.Module):
    """FC-400 with surrogate gradient. Direct SG counterpart to exp6 FC-400 STDP."""

    def __init__(self, input_dim: int, hidden: int = 400, n_classes: int = 10,
                 lif_tau: float = TAU, lif_vth: float = V_THRESHOLD):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden, bias=False)
        self.lif1 = _lif(lif_tau, lif_vth)
        self.fc_out = nn.Linear(hidden, n_classes)
        self.hidden = hidden

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        """x_seq: [T, B, D] → logits [B, n_classes]"""
        functional.reset_net(self)
        T, B = x_seq.shape[:2]
        spike_sum = torch.zeros(B, self.hidden, device=x_seq.device)
        for t in range(T):
            spike_sum = spike_sum + self.lif1(self.fc1(x_seq[t]))
        return self.fc_out(spike_sum / T)

    @torch.no_grad()
    def get_representation(self, x_seq: torch.Tensor) -> torch.Tensor:
        """Returns mean spike-rate [B, hidden] for LR-readout evaluation."""
        functional.reset_net(self)
        T, B = x_seq.shape[:2]
        spike_sum = torch.zeros(B, self.hidden, device=x_seq.device)
        for t in range(T):
            spike_sum = spike_sum + self.lif1(self.fc1(x_seq[t]))
        return spike_sum / T


class SGConvLocal(nn.Module):
    """
    Single-layer LocalConv SG.
    Equivalent inductive bias to LocalConvSTDPSNN in exp6, trained with SG.
    Conv2d(C, n_filters, 5, s=2, p=2) → LIF → GAP → Linear(n_filters, n_classes)
    """

    def __init__(self, in_channels: int, img_h: int, img_w: int,
                 n_filters: int = 64, n_classes: int = 10,
                 lif_tau: float = TAU, lif_vth: float = V_THRESHOLD):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, n_filters, kernel_size=5,
                               stride=2, padding=2, bias=False)
        self.lif1 = _lif(lif_tau, lif_vth)
        self.fc_out = nn.Linear(n_filters, n_classes)
        self.n_filters = n_filters
        self.in_channels = in_channels
        self.img_h = img_h
        self.img_w = img_w

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        """x_seq: [T, B, C, H, W] → logits [B, n_classes]"""
        functional.reset_net(self)
        T, B = x_seq.shape[:2]
        spike_sum = torch.zeros(B, self.n_filters, device=x_seq.device)
        for t in range(T):
            s = self.lif1(self.conv1(x_seq[t]))             # [B, n_filters, H', W']
            spike_sum = spike_sum + s.mean(dim=(-2, -1))    # GAP → [B, n_filters]
        return self.fc_out(spike_sum / T)

    @torch.no_grad()
    def get_representation(self, x_seq: torch.Tensor) -> torch.Tensor:
        functional.reset_net(self)
        T, B = x_seq.shape[:2]
        spike_sum = torch.zeros(B, self.n_filters, device=x_seq.device)
        for t in range(T):
            s = self.lif1(self.conv1(x_seq[t]))
            spike_sum = spike_sum + s.mean(dim=(-2, -1))
        return spike_sum / T


class SGConv2Local(nn.Module):
    """
    2-layer LocalConv SG.
    Tests whether SG resolves the multi-layer failure observed in STDP (Finding 16).
    Conv2d(C, n1, 5, s=2) → LIF → Conv2d(n1, n2, 3, s=1, p=1) → LIF → GAP → Linear
    CIFAR: L1=16×16, K1=75; L2=16×16, K2=n1×9 (e.g. 576 for n1=64).
    """

    def __init__(self, in_channels: int, img_h: int, img_w: int,
                 n1: int = 64, n2: int = 128, n_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, n1, kernel_size=5,
                               stride=2, padding=2, bias=False)
        self.lif1 = _lif()
        self.conv2 = nn.Conv2d(n1, n2, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.lif2 = _lif()
        self.fc_out = nn.Linear(n2, n_classes)
        self.n1 = n1
        self.n2 = n2
        self.n_filters = n2
        self.in_channels = in_channels
        self.img_h = img_h
        self.img_w = img_w

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        """x_seq: [T, B, C, H, W] → logits [B, n_classes]"""
        functional.reset_net(self)
        T, B = x_seq.shape[:2]
        spike_sum = torch.zeros(B, self.n2, device=x_seq.device)
        for t in range(T):
            s1 = self.lif1(self.conv1(x_seq[t]))            # [B, n1, H', W']
            s2 = self.lif2(self.conv2(s1))                  # [B, n2, H', W']
            spike_sum = spike_sum + s2.mean(dim=(-2, -1))   # GAP → [B, n2]
        return self.fc_out(spike_sum / T)

    @torch.no_grad()
    def get_representation(self, x_seq: torch.Tensor) -> torch.Tensor:
        functional.reset_net(self)
        T, B = x_seq.shape[:2]
        spike_sum = torch.zeros(B, self.n2, device=x_seq.device)
        for t in range(T):
            s1 = self.lif1(self.conv1(x_seq[t]))
            s2 = self.lif2(self.conv2(s1))
            spike_sum = spike_sum + s2.mean(dim=(-2, -1))
        return spike_sum / T


class PoissonEncoderConvT:
    """Poisson encoder that preserves spatial dims for Conv SG models."""

    def __init__(self, T: int, scale: float = 1.0):
        self.T = T
        self.scale = scale

    def __call__(self, imgs: torch.Tensor) -> torch.Tensor:
        """imgs: [B, C, H, W] → [T, B, C, H, W]"""
        probs = (imgs * self.scale).unsqueeze(0).expand(self.T, -1, -1, -1, -1)
        probs = torch.clamp(probs, 0.0, 1.0)
        return (torch.rand_like(probs) < probs).float()


# =============================================================================
# Revision additions (NEUCOM-D-26-17351). Nothing above this line is changed
# unless a model is built with kwta=True, so the published SG runs reproduce.
# =============================================================================
from spikingjelly.activation_based import base  # noqa: E402


class KWTALIF(base.MemoryModule):
    """LIF with ATan surrogate and a forward k-winner-take-all (reviewer 3.4).

    Same dynamics as the LIFNode used above (tau, hard reset to 0, detached
    reset) plus the lateral inhibition of the STDP arm, applied over the
    channel axis at every location: among the neurons that cross threshold at
    a timestep only the k with the largest membrane potential emit a spike;
    the losers keep their potential. The winner mask is not differentiated.
    """

    def __init__(self, k: int, tau: float = TAU, v_threshold: float = V_THRESHOLD):
        super().__init__()
        self.k, self.tau, self.v_threshold = int(k), tau, v_threshold
        self.surrogate_function = surrogate.ATan()
        self.register_memory('v', 0.)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v = self.v + (x - self.v) / self.tau
        spike = self.surrogate_function(v - self.v_threshold)
        if self.k < x.shape[1]:
            with torch.no_grad():
                scores = torch.where(spike > 0, v, torch.full_like(v, float('-inf')))
                idx = scores.topk(self.k, dim=1).indices
                mask = torch.zeros_like(spike).scatter_(1, idx, 1.0)
            spike = spike * mask
        self.v = v * (1.0 - spike.detach())
        return spike


def enable_kwta(model: nn.Module) -> nn.Module:
    """Swap every LIF of an SG model for its k-WTA counterpart, with the k the
    STDP arm uses for the same layer: M//10, and n1//4 for the first layer of
    the two-layer model (as in LocalConv2SNN)."""
    two_layer = hasattr(model, 'lif2')
    for name in ('lif1', 'lif2'):
        if not hasattr(model, name):
            continue
        if name == 'lif1':
            m = getattr(model, 'n1', None) or getattr(model, 'n_filters', None) \
                or getattr(model, 'hidden')
            k = max(1, m // 4) if two_layer else max(1, m // 10)
        else:
            k = max(1, model.n2 // 10)
        setattr(model, name, KWTALIF(k))
    return model


class SGLocal(nn.Module):
    """Supervised, layer-local learning (reviewers 3.2 / 4.2).

    Every layer is trained by its own classification loss, read through a
    FIXED random linear readout, and the input to the next layer is detached,
    so label information reaches every layer but no gradient ever crosses a
    layer boundary - the ingredient surrogate-gradient BPTT adds and STDP
    lacks is removed, while supervision is kept. (DECOLLE-style; Kaiser et
    al. 2020.)

    mode='online' : also local in time. Membrane potentials and the readout
                    trace are detached between timesteps, and the loss is
                    applied at every timestep to a low-pass-filtered spike
                    trace. No backpropagation through time at all.
    mode='bptt'   : layer-local in space only. The loss is applied to the
                    time-averaged rate and gradients flow through time
                    *within* the layer.

    Architectures mirror the SG models above (same convolutions, same LIF).
    forward() returns one tensor of logits per layer, shaped [n_t, B, classes]
    (n_t = T for 'online', 1 for 'bptt'); the last layer's time-mean is the
    network's own prediction.
    """

    ARCHS = {
        'fc':             [('fc', 400)],
        'conv_local_64':  [('conv5', 64)],
        'conv_local_128': [('conv5', 128)],
        'conv2_local':    [('conv5', 64), ('conv3', 128)],
    }

    def __init__(self, arch: str, in_channels: int, input_dim: int,
                 n_classes: int = 10, mode: str = 'online', trace_decay: float = 0.8):
        super().__init__()
        assert mode in ('online', 'bptt')
        self.mode, self.trace_decay = mode, trace_decay
        self.is_fc = (arch == 'fc')
        self.layers, self.lifs, self.readouts = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        c_in = in_channels
        for kind, width in self.ARCHS[arch]:
            if kind == 'fc':
                self.layers.append(nn.Linear(input_dim, width, bias=False))
            elif kind == 'conv5':
                self.layers.append(nn.Conv2d(c_in, width, 5, stride=2, padding=2, bias=False))
            else:
                self.layers.append(nn.Conv2d(c_in, width, 3, stride=1, padding=1, bias=False))
            self.lifs.append(_lif())
            ro = nn.Linear(width, n_classes)
            for p in ro.parameters():
                p.requires_grad_(False)          # fixed random readout
            self.readouts.append(ro)
            c_in = width
        self.n_filters = c_in

    @staticmethod
    def _pool(s: torch.Tensor) -> torch.Tensor:
        return s.mean(dim=(-2, -1)) if s.dim() == 4 else s

    def forward(self, x_seq: torch.Tensor) -> list:
        functional.reset_net(self)
        T = x_seq.shape[0]
        n = len(self.layers)
        out = [[] for _ in range(n)]
        acc = [0.0] * n                       # running spike sum (bptt) / trace (online)
        for t in range(T):
            h = x_seq[t]
            for l in range(n):
                s = self.lifs[l](self.layers[l](h))
                g = self._pool(s)
                if self.mode == 'online':
                    prev = acc[l].detach() if torch.is_tensor(acc[l]) else 0.0
                    acc[l] = self.trace_decay * prev + g
                    out[l].append(self.readouts[l](acc[l] * (1.0 - self.trace_decay)))
                    self.lifs[l].v = self.lifs[l].v.detach()
                else:
                    acc[l] = acc[l] + g
                h = s.detach()                # no gradient across the layer boundary
        if self.mode == 'bptt':
            return [self.readouts[l](acc[l] / T).unsqueeze(0) for l in range(n)]
        return [torch.stack(o) for o in out]

    @torch.no_grad()
    def get_representation(self, x_seq: torch.Tensor) -> torch.Tensor:
        functional.reset_net(self)
        T = x_seq.shape[0]
        total = 0.0
        for t in range(T):
            h = x_seq[t]
            for l in range(len(self.layers)):
                h = self.lifs[l](self.layers[l](h))
            total = total + self._pool(h)
        return total / T
