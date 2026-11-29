"""
Hybrid models for exp8 (NE1): frozen Local-STDP conv1 + trainable SG layers.

The STDP filters are L1-normalised to a magnitude tuned for the STDP model's
own IP-LIF (learned per-neuron thresholds + lateral inhibition). Dropped raw
into a vanilla ATan LIF (v_threshold=1.0) they land in a dead firing regime,
so a *trainable* BatchNorm2d is inserted right after the (frozen) conv1 to
rescale/shift the frozen features into the LIF's sensitive range. Only the
conv1 *weights* are frozen — BN, conv2 and the head are trained by SG/BPTT.

  HybridConvLocal  : frozen conv1 -> BN -> LIF -> GAP -> Linear   (linear head)
  HybridConv2Local : frozen conv1 -> BN -> LIF -> conv2 -> BN -> LIF -> GAP -> Linear
                     (depth-fix test: does SG-on-top repair STDP's depth ceiling?)
"""
import torch
import torch.nn as nn
from spikingjelly.activation_based import neuron, surrogate, functional

TAU = 2.0
V_THRESHOLD = 1.0
KERNEL, STRIDE, PADDING = 5, 2, 2


def _lif():
    return neuron.LIFNode(tau=TAU, v_threshold=V_THRESHOLD,
                          surrogate_function=surrogate.ATan(), detach_reset=True)


class HybridConvLocal(nn.Module):
    """Frozen STDP conv1 + trainable BN + LIF + GAP + linear head."""

    def __init__(self, in_channels, img_h, img_w, n_filters=64, n_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, n_filters, KERNEL, STRIDE, PADDING, bias=False)
        self.bn1 = nn.BatchNorm2d(n_filters)
        self.lif1 = _lif()
        self.fc_out = nn.Linear(n_filters, n_classes)
        self.n_filters = n_filters

    def forward(self, x_seq):
        functional.reset_net(self)
        T, B = x_seq.shape[:2]
        acc = torch.zeros(B, self.n_filters, device=x_seq.device)
        for t in range(T):
            s = self.lif1(self.bn1(self.conv1(x_seq[t])))
            acc = acc + s.mean(dim=(-2, -1))
        return self.fc_out(acc / T)

    @torch.no_grad()
    def get_representation(self, x_seq):
        functional.reset_net(self)
        T, B = x_seq.shape[:2]
        acc = torch.zeros(B, self.n_filters, device=x_seq.device)
        for t in range(T):
            s = self.lif1(self.bn1(self.conv1(x_seq[t])))
            acc = acc + s.mean(dim=(-2, -1))
        return acc / T


class HybridConv2Local(nn.Module):
    """Frozen STDP conv1 + BN + LIF, then trainable conv2 + BN + LIF + GAP + head."""

    def __init__(self, in_channels, img_h, img_w, n1=64, n2=128, n_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, n1, KERNEL, STRIDE, PADDING, bias=False)
        self.bn1 = nn.BatchNorm2d(n1)
        self.lif1 = _lif()
        self.conv2 = nn.Conv2d(n1, n2, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(n2)
        self.lif2 = _lif()
        self.fc_out = nn.Linear(n2, n_classes)
        self.n1, self.n2, self.n_filters = n1, n2, n2

    def forward(self, x_seq):
        functional.reset_net(self)
        T, B = x_seq.shape[:2]
        acc = torch.zeros(B, self.n2, device=x_seq.device)
        for t in range(T):
            s1 = self.lif1(self.bn1(self.conv1(x_seq[t])))
            s2 = self.lif2(self.bn2(self.conv2(s1)))
            acc = acc + s2.mean(dim=(-2, -1))
        return self.fc_out(acc / T)

    @torch.no_grad()
    def get_representation(self, x_seq):
        functional.reset_net(self)
        T, B = x_seq.shape[:2]
        acc = torch.zeros(B, self.n2, device=x_seq.device)
        for t in range(T):
            s1 = self.lif1(self.bn1(self.conv1(x_seq[t])))
            s2 = self.lif2(self.bn2(self.conv2(s1)))
            acc = acc + s2.mean(dim=(-2, -1))
        return acc / T
