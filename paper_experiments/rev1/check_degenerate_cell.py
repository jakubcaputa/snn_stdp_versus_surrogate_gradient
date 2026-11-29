"""
Revision (reviewers 3.1 / 4.1) - the "global forward + per-location update"
cell of the F1 x F2 x F3 design is not an independent condition.
=======================================================================
Under the global forward pass (Eq. 1) there is one spike vector per sample,
with no location index, and the eligibility traces are linear in the patch.
A per-location update therefore averages to exactly the averaged update:

    (1/L) sum_l  x_pre[l] (x) s   =   ( (1/L) sum_l x_pre[l] ) (x) s .

This script confirms it numerically. It trains the SAME global-forward network
twice from identical weights on identical input, once with the published
averaged update and once with an explicit per-location update (one trace per
sample and location, the bookkeeping of the per-location family), with and
without the learning-side winner-take-all, and reports the largest difference
between the two weight matrices.

    python paper_experiments/rev1/check_degenerate_cell.py [--dataset cifar]
"""
import argparse
import os
import sys

import torch
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'src'))
from models import ModelConfig, STDPUpdaterPerSample, PoissonEncoderT, normalize_weights  # noqa: E402
from datasets import get_datasets  # noqa: E402
from paper_experiments.exp6_unified.conv_snn_exp6 import SmallConvSTDPSNN  # noqa: E402


class PerLocationUpdater(STDPUpdaterPerSample):
    """Per-location bookkeeping on the global-forward model: traces are
    [B*L, K] / [B*L, H]; the single spike vector of a sample is the
    postsynaptic event at every one of its L locations."""

    def _local(self, x_t, s_t):
        m = self.model
        B = s_t.shape[0]
        x = x_t.view(B, m.in_channels, m.img_h, m.img_w)
        p = F.unfold(x, kernel_size=m.kernel_size, stride=m.stride, padding=m.padding)
        L = p.shape[2]
        p = p.permute(0, 2, 1).reshape(B * L, -1)                 # [B*L, K]
        s = s_t.unsqueeze(1).expand(B, L, s_t.shape[1]).reshape(B * L, -1)
        return p, s

    def init_traces(self, batch_size, input_dim, hidden_size, device):
        m = self.model
        L = F.unfold(torch.zeros(1, m.in_channels, m.img_h, m.img_w),
                     kernel_size=m.kernel_size, stride=m.stride, padding=m.padding).shape[2]
        self.pre_trace = torch.zeros(batch_size * L, m.patch_dim, device=device, dtype=torch.float64)
        self.post_trace = torch.zeros(batch_size * L, hidden_size, device=device, dtype=torch.float64)

    def update_traces_on_spikes(self, x_t, s_t):
        p, s = self._local(x_t, s_t)
        self.pre_trace += p
        self.post_trace += s

    def apply_stdp_batch(self, x_t, s_t):
        p, s = self._local(x_t, s_t)
        saved = self.model._patches_avg
        self.model._patches_avg = p            # parent reads x_eff from here
        super().apply_stdp_batch(x_t, s)
        self.model._patches_avg = saved


def run(dataset, k_wta, local, n_batches, B, device):
    torch.manual_seed(0)
    cfg = ModelConfig(dataset=dataset)
    model = SmallConvSTDPSNN(in_channels=cfg.in_channels, img_h=cfg.input_height,
                             img_w=cfg.input_width, n_filters=64,
                             v_threshold=cfg.v_threshold_cnn, eta_ip=0.0,
                             lateral_inhibition_k=6).to(device).double()
    Upd = PerLocationUpdater if local else STDPUpdaterPerSample
    upd = Upd(model, A_plus=cfg.A_plus, A_minus=cfg.A_minus, tau_pre=20., tau_post=20.,
              w_min=cfg.w_min, w_max=cfg.w_max, k_wta=k_wta)
    enc = PoissonEncoderT(T=cfg.T, scale=cfg.encoder_scale)
    from paper_experiments.exp2_dead_neurons.run_stdp_3factor import _resolve_data_dir
    data_dir = _resolve_data_dir(dataset)
    tr, _ = get_datasets(dataset=dataset, data_dir=data_dir)
    g = torch.Generator().manual_seed(0)
    D = cfg.in_channels * cfg.input_height * cfg.input_width
    for _ in range(n_batches):
        idx = torch.randint(0, len(tr), (B,), generator=g)
        imgs = torch.stack([tr[int(i)][0] for i in idx]).to(device)
        torch.manual_seed(int(idx[0]))                    # same Poisson draw in both arms
        spikes = enc(imgs).double()
        upd.init_traces(B, D, 64, device)
        if not local:
            upd.pre_trace, upd.post_trace = upd.pre_trace.double(), upd.post_trace.double()
        model.reset()
        for t in range(cfg.T):
            s, _ = model(spikes[t])
            s = s.double()
            upd.decay_traces()
            upd.update_traces_on_spikes(spikes[t], s)
            upd.apply_stdp_batch(spikes[t], s)
        normalize_weights(model.W, target_norm=cfg.weight_norm_target, dim=0, norm_type='L1')
    return model.W.detach().clone()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='cifar', choices=['cifar', 'mnist'])
    ap.add_argument('--batches', type=int, default=20)
    ap.add_argument('--batch-size', type=int, default=64)
    a = ap.parse_args()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    for k in (6, None):
        Wa = run(a.dataset, k, False, a.batches, a.batch_size, dev)
        Wl = run(a.dataset, k, True, a.batches, a.batch_size, dev)
        W0 = torch.rand_like(Wa)
        print(f'{a.dataset}  learning-side WTA={"on" if k else "off"}:  '
              f'max|W_avg - W_local| = {float((Wa - Wl).abs().max()):.3e}   '
              f'(mean|W| = {float(Wa.abs().mean()):.3e}, '
              f'{a.batches} minibatches x T steps, float64)')


if __name__ == '__main__':
    main()
