"""
Model definitions and configurations for STDP-based SNNs.
Supports both MNIST and CIFAR datasets with appropriate channel counts.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from spikingjelly.activation_based import neuron, surrogate, base


# -------------------------
# Config System
# -------------------------
# Dataset-name groups. Everything in EVENT_NAMES is natively temporal: runners
# iterate the data's own time axis (T=20) instead of Poisson-encoding a frame.
NMNIST_NAMES = ('nmnist', 'n_mnist', 'n-mnist', 'nmnist_shuf', 'nmnist_static')
DVS_NAMES = ('cifar10dvs', 'dvsgesture')
EVENT_NAMES = NMNIST_NAMES + DVS_NAMES


class ModelConfig:
    """Configuration for model architecture based on dataset."""
    
    def __init__(self, dataset='mnist'):
        """
        Args:
            dataset: 'mnist' or 'cifar'
        """
        self.dataset = dataset.lower()
        
        if self.dataset == 'mnist':
            self.in_channels = 1
            self.input_height = 28
            self.input_width = 28
            self.num_classes = 10
        elif self.dataset == 'cifar':
            self.in_channels = 3
            self.input_height = 32
            self.input_width = 32
            self.num_classes = 10
        elif self.dataset in NMNIST_NAMES:
            # Two polarity channels, 34×34 spatial (Orchard et al., 2015).
            # nmnist_shuf / nmnist_static are the temporal-structure controls
            # (revision): same data, time bins shuffled / collapsed to rates.
            self.in_channels = 2
            self.input_height = 34
            self.input_width = 34
            self.num_classes = 10
        elif self.dataset in DVS_NAMES:
            # Second event benchmarks (revision, reviewer 3.8): 128×128 DVS
            # recordings sum-pooled to 32×32, two polarity channels, T=20.
            self.in_channels = 2
            self.input_height = 32
            self.input_width = 32
            self.num_classes = 11 if self.dataset == 'dvsgesture' else 10
        else:
            raise ValueError(f"Unknown dataset: {dataset}")
        
        # Convolutional STDP layer
        self.kernel_size = 7
        self.out_maps = 32
        self.stride = 2
        self.padding = 0
        
        # STDP hyperparameters - DATASET SPECIFIC
        # Based on Diehl & Cook (2015) "Unsupervised learning of digit recognition
        # using STDP" and Kheradpisheh et al. (2018) "STDP-based spiking deep CNNs".
        # Uses multiplicative STDP (both FC and CNN) with slight LTD bias (ratio 1:1.05)
        # to prevent weight saturation and encourage competition.
        self.w_min = 0.0
        self.w_max = 1.0
        self.use_multiplicative = True
        
        if self.dataset == 'mnist':
            # Diehl & Cook (2015): A+/A- ratio ~1:1.05, magnitudes ~0.005-0.01
            # Multiplicative rule handles weight stability; small LR for gradual learning
            # Increased A+ slightly to give LTP more room for selectivity
            self.A_plus = 0.006           # Slightly increased for stronger potentiation
            self.A_minus = 0.00525        # Ratio ~1:0.875 (less LTD bias to allow weight growth)
        else:  # cifar
            # CIFAR has 4x more inputs (3072 vs 784) and higher pixel intensities
            # Kheradpisheh et al. (2018): similar LR range, slightly lower for stability
            # Run 4: A_plus/A_minus increased for stronger selectivity
            self.A_plus = 0.008           # Increased for stronger potentiation
            self.A_minus = 0.007          # Ratio ~1:0.875 (LTP-dominant)
        
        # Competition / inhibition
        self.k_wta = 1  # winners per patch
        
        # Homeostasis / normalization (scaled by input channels for CIFAR compatibility)
        # For CIFAR (3 channels), effective target is higher to maintain spiking
        self.target_norm = 5.0 * self.in_channels
        
        # Enable weight normalization for FC models to prevent collapse
        self.use_weight_norm = True
        self.weight_norm_target = 15.0  # Target L1 norm per neuron (raised from 10 for more expressive weights)
        
        # ===== UNIFORM TRAINING SETTINGS (for fair comparison) =====
        self.num_epochs = 30           # epochs for both STDP and surrogate gradient
        self.T = 10                    # timesteps - increased for proper STDP temporal dynamics
        self.batch_size = 2048         # batch size (increased for faster training on A100)
        self.learning_rate = 1e-3      # learning rate for surrogate gradient
        self.hidden_size = 400         # hidden layer size for MLP
        
        # STDP-specific training
        # Diehl & Cook (2015) used 1-3 passes with 350 timesteps; we compensate
        # with more epochs at fewer timesteps.
        self.num_epochs_stdp = 25      # 25 epochs (reduced from 50 for speed)
        self.T_stdp = 4                # Reduced timesteps (from 8) for faster STDP
        self.stdp_subset_ratio = 0.25  # Use 25% of training data for STDP (was 0.5)
        self.stdp_update_freq = 4      # Update every 4 batches (was 2)
        
        # Dataset-specific STDP encoder and threshold settings
        #
        # Threshold calculation rationale (with multiplicative STDP, Diehl & Cook 2015):
        # Expected current I ≈ n_active_inputs × mean_weight
        # With weight_norm_target and Poisson encoding, set threshold to produce
        # ~30-60% initial firing rate. Multiplicative STDP then creates selectivity.
        #
        # APRIL 11 RUN DIAGNOSIS:
        #   - FC MNIST/CIFAR: 100% firing (threshold 0.25/3.5 far too low for input current)
        #   - CNN CIFAR: 99.9% firing (encoder_scale=2.0 + low threshold saturated network)
        #   - Root cause: FC used additive STDP → weight collapse → all neurons fire uniformly
        #
        if self.dataset == 'mnist':
            # MNIST: 784 inputs, ~200 non-zero pixels per digit
            # With scale=5.0: ~200 active inputs, weight_norm=10 → mean|w|≈0.013
            # Expected I ≈ 200 × 0.013 = 2.6; threshold=1.5 → ~60% initial firing
            # Multiplicative STDP creates bimodal weights → selective firing over epochs
            self.encoder_scale = 5.0       # Keep - works for CNN, sufficient for FC
            self.v_threshold_fc = 1.5      # Calibrated for expected current with weight_norm=10
            self.v_threshold_cnn = 0.5     # Keep - CNN MNIST works perfectly (30% firing, 97% acc)
        elif self.dataset in EVENT_NAMES:
            # N-MNIST: 2*34*34=2312 inputs, frames already temporal (T=20).
            # No Poisson encoding is applied — runners iterate the data's own
            # time axis, so encoder_scale is unused. Threshold sized for the
            # mean firing fraction of a normalized event frame (~18%) × 2312
            # inputs × mean|w|≈0.02 ≈ 8 — keep modest fc threshold for ~50% init.
            self.encoder_scale = 1.0
            self.v_threshold_fc = 2.0
            self.v_threshold_cnn = 0.5
        else:  # cifar
            # CIFAR: 3072 inputs, ~1400 active with scale=1.0 (mean pixel ~0.45)
            # weight_norm=15 → mean|w|≈0.005, I ≈ 1400 × 0.005 = 7.0
            # CNN: 147 inputs/patch, target_norm=15 → mean|w|≈0.10, WTA limits activity
            self.encoder_scale = 1.0       # Reduced from 2.0 - prevents input saturation
            self.v_threshold_fc = 5.0      # Raised from 3.5 to reduce firing rate from 0.85→~0.5
            self.v_threshold_cnn = 5.0     # Up from 4.0 - prevents post-LIF saturation

        # N-MNIST is natively temporal; force T=20 to match the pre-built frames
        # tree, and shrink batch size to keep memory in check (samples are
        # 20×2×34×34 floats each).
        if self.dataset in EVENT_NAMES:
            self.T = 20
            self.T_stdp = 20
            self.batch_size = 256
        self.num_epochs_readout = None # For future readout training
        
        # Readout
        self.use_sklearn_readout = True
        
        # Dataset limiting
        self.max_train_samples = None  # None = use full dataset
        self.max_test_samples = None   # None = use full dataset
        
        # Compute output spatial dimensions
        self.compute_output_dims()
    
    def compute_output_dims(self):
        """Compute output spatial dimensions after convolution."""
        H_out = (self.input_height + 2 * self.padding - self.kernel_size) // self.stride + 1
        W_out = (self.input_width + 2 * self.padding - self.kernel_size) // self.stride + 1
        self.output_height = H_out
        self.output_width = W_out
        self.num_patches = H_out * W_out


# -------------------------
# Utilities
# -------------------------
def clamp_weights(W, w_min=0.0, w_max=1.0):
    """Clamp weights to [w_min, w_max]."""
    with torch.no_grad():
        W.clamp_(w_min, w_max)


def normalize_weights(W, target_norm=10.0, dim=0, eps=1e-8, norm_type='L1'):
    """
    Normalize weights so that each neuron has a target L1 (or L2) norm.

    Args:
        W: weight tensor [input_dim, hidden_size] for FC or [out_maps, K] for conv
        target_norm: target norm per neuron
        dim: dimension to normalize over (0 for FC input weights, 1 for conv input)
        eps: small constant for numerical stability
        norm_type: 'L1' (default) or 'L2'. L1 is the historic default and
            encourages sparse bimodal solutions (corners of the L1 ball).
            L2 is gentler — neurons can rebalance between dimensions without
            paying a sparsity cost — useful when the L1 constraint plus
            per-batch normalization is over-constraining the network and
            forcing every neuron onto identical weight-magnitude profiles
            (w_norm_std==0 in the diagnostic).
    """
    with torch.no_grad():
        if norm_type == 'L1':
            current_norm = W.abs().sum(dim=dim, keepdim=True) + eps
        elif norm_type == 'L2':
            current_norm = W.pow(2).sum(dim=dim, keepdim=True).sqrt() + eps
        else:
            raise ValueError(f"Unknown norm_type {norm_type!r}; use 'L1' or 'L2'.")
        scale = target_norm / current_norm
        W.mul_(scale)


class PoissonEncoder:
    """Poisson encoder: converts images to spike trains."""
    
    def __init__(self, T, scale=5.0):
        """
        Args:
            T: number of timesteps
            scale: scaling factor for spike rates (5.0 works well for both MNIST and CIFAR)
        """
        self.T = T
        self.scale = scale
    
    def __call__(self, imgs):
        """
        Args:
            imgs: [B, C, H, W] or [B, D] in [0, 1]
        
        Returns:
            spikes: [T, B, C, H, W] or [T, B, D] binary spikes
        """
        if imgs.dim() == 4:
            # Image input [B, C, H, W]
            B, C, H, W = imgs.shape
            probs = (imgs * self.scale).unsqueeze(0).expand(self.T, -1, -1, -1, -1)  # [T, B, C, H, W]
            probs = torch.clamp(probs, 0.0, 1.0)  # ensure valid probabilities
        elif imgs.dim() == 2:
            # Flattened input [B, D]
            probs = (imgs * self.scale).unsqueeze(0).expand(self.T, -1, -1)  # [T, B, D]
            probs = torch.clamp(probs, 0.0, 1.0)  # ensure valid probabilities
        else:
            raise ValueError(f"Unsupported input dimension: {imgs.dim()}. Expected 2 or 4.")
        rand = torch.rand_like(probs)
        spikes = (rand < probs).float()
        return spikes


# -------------------------
# Conv STDP Model
# -------------------------
class ConvSTDPModel(nn.Module):
    """
    Convolutional STDP model with LIF neurons.
    Implements local Winner-Take-All competition per spatial patch.
    """
    
    def __init__(self, in_channels, out_maps, kernel_size, stride=1, padding=0, v_threshold=0.5):
        """
        Args:
            in_channels: number of input channels (e.g., 1 for MNIST, 3 for CIFAR)
            out_maps: number of convolutional filters
            kernel_size: kernel size for convolution
            stride: stride for convolution
            padding: padding for convolution
            v_threshold: LIF threshold (lowered to 0.5 for easier spiking)
        """
        super().__init__()
        self.in_channels = in_channels
        self.out_maps = out_maps
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        
        # Store conv kernels as [out_maps, in_channels * kernel_size * kernel_size]
        K = in_channels * kernel_size * kernel_size
        # Weight initialization: scale inversely with number of inputs
        # For CIFAR (K=147 for 3x7x7), need lower weights to prevent saturation
        # For MNIST (K=49 for 1x7x7), can have higher weights
        init_scale = 1.0 / np.sqrt(K)  # Xavier-like scaling
        self.W = nn.Parameter(torch.rand(out_maps, K) * init_scale * 2 + init_scale * 0.5)  # range [0.5*s, 2.5*s]
        
        # LIF neuron for spike generation with lower threshold
        self.lif = neuron.LIFNode(v_threshold=v_threshold, tau=2.0)
    
    def forward_conv(self, x):
        """
        Compute convolution using unfold operation.
        
        Args:
            x: [B, C, H, W] binary spikes
        
        Returns:
            out: [B, out_maps, L] pre-activation
            patches: [B, K, L] unfolded patches
        """
        # Extract patches: [B, C*K*K, L] where K is kernel size
        patches = F.unfold(x, kernel_size=self.kernel_size, stride=self.stride, padding=self.padding)  # [B, K, L]
        B, K, L = patches.shape
        
        # Compute pre-activation: patches[b,k,l] @ W[out,k]^T
        Wt = self.W.t()  # [K, out_maps]
        out = torch.matmul(patches.permute(0, 2, 1), Wt)  # [B, L, out_maps]
        out = out.permute(0, 2, 1)  # [B, out_maps, L]
        
        return out, patches
    
    def lif_forward(self, I, H_out, W_out):
        """
        Generate spikes using LIF neuron.
        
        Args:
            I: [B, out_maps, L] pre-activation
            H_out: output height
            W_out: output width
        
        Returns:
            s: [B, out_maps, H_out, W_out] spikes
            V: [B, out_maps, H_out, W_out] membrane potential
        """
        B, out, L = I.shape
        I_spatial = I.view(B, out, H_out, W_out)
        s = self.lif(I_spatial)  # [B, out, H_out, W_out]
        return s, I_spatial
    
    def reset(self):
        """Reset LIF neuron state."""
        self.lif.reset()


# -------------------------
# STDP Updater
# -------------------------
class ConvSTDPUpdater:
    """Applies STDP updates to convolutional kernels."""
    
    def __init__(self, model: ConvSTDPModel, A_plus=0.03, A_minus=0.03, 
                 use_multiplicative=True, w_min=0.0, w_max=1.0, device='cpu'):
        """
        Args:
            model: ConvSTDPModel instance
            A_plus: LTP strength
            A_minus: LTD strength
            use_multiplicative: whether to use multiplicative STDP
            w_min: minimum weight bound
            w_max: maximum weight bound
            device: torch device
        """
        self.model = model
        self.A_plus = A_plus
        self.A_minus = A_minus
        self.use_multiplicative = use_multiplicative
        self.w_min = w_min
        self.w_max = w_max
        self.device = device
    
    def update(self, patches, post_mask):
        """
        Apply batch-aggregated STDP update.
        
        Args:
            patches: [B, K, L] unfolded input patches
            post_mask: [B, out_maps, L] binary mask of winners
        """
        W = self.model.W  # [out_maps, K]
        B, K, L = patches.shape
        out = W.shape[0]
        
        with torch.no_grad():
            # Aggregate pre-patterns that caused post spikes
            temp = patches.unsqueeze(1) * post_mask.unsqueeze(2)  # [B, out_maps, K, L]
            agg_pre = temp.sum(dim=(0, 3))  # [out_maps, K]
            
            # Normalize by post spikes per map to avoid scale issues
            post_spikes_per_map = post_mask.sum(dim=(0, 2)).clamp(min=1.0)  # [out_maps]
            agg_pre = agg_pre / post_spikes_per_map.unsqueeze(1)
            
            # LTP
            delta_w_plus = self.A_plus * agg_pre  # [out_maps, K]
            
            # LTD (practical approximation)
            pre_activity_global = patches.sum(dim=(0, 2)) / (B * L)  # [K]
            delta_w_minus = self.A_minus * pre_activity_global.unsqueeze(0)  # [1, K]
            
            if self.use_multiplicative:
                # Multiplicative rule prevents saturation
                W += delta_w_plus * (1.0 - W)
                W -= delta_w_minus * W
            else:
                W += delta_w_plus
                W -= delta_w_minus
            
            # Clamp weights
            clamp_weights(W, self.w_min, self.w_max)


# -------------------------
# Helper Functions
# -------------------------
def compute_output_dims(H_in, W_in, kernel, stride, pad):
    """Compute output spatial dimensions after convolution."""
    H_out = (H_in + 2 * pad - kernel) // stride + 1
    W_out = (W_in + 2 * pad - kernel) // stride + 1
    return H_out, W_out


# -------------------------
# Poisson Encoder for Flattened Input (for fully-connected SNNs)
# -------------------------
class PoissonEncoderT:
    """Poisson encoder for flattened images (fully-connected layers)."""
    
    def __init__(self, T, scale=5.0):
        """
        Args:
            T: number of timesteps
            scale: scaling factor for spike rates (increased to 5.0 for better spiking across datasets)
        """
        self.T = T
        self.scale = scale
    
    def __call__(self, imgs):
        """
        Args:
            imgs: [B, C, H, W] in [0, 1]
        
        Returns:
            spikes: [T, B, D] where D = C*H*W (flattened)
        """
        B, C, H, W = imgs.shape
        imgs_flat = imgs.view(B, -1)  # [B, D]
        # Create random numbers for T timesteps with scaling
        probs = (imgs_flat * self.scale).unsqueeze(0).expand(self.T, -1, -1)  # [T, B, D]
        probs = torch.clamp(probs, 0.0, 1.0)  # ensure valid probabilities
        rand = torch.rand_like(probs)
        spikes = (rand < probs).float()
        return spikes  # [T, B, D]


# -------------------------
# Simple Fully-Connected SNN with STDP
# -------------------------
class SimpleSNN_STDP(nn.Module):
    """Single-layer fully-connected SNN with STDP learning."""
    
    def __init__(self, input_dim, hidden_size, v_threshold=0.5):
        """
        Args:
            input_dim: input dimension (flattened)
            hidden_size: number of hidden spiking neurons
            v_threshold: LIF threshold voltage (lowered to 0.5 for easier spiking)
        """
        super().__init__()
        self.input_dim = input_dim
        self.hidden_size = hidden_size
        
        # Weight matrix from input -> hidden (updated with STDP)
        # IMPORTANT: Weight initialization is critical for spiking activity!
        # For high-dimensional inputs (MNIST: 784, CIFAR: 3072), we need weights
        # that are large enough to generate sufficient membrane current to spike.
        # 
        # With Poisson encoding (scale=5.0), expect ~60% of pixels to spike per timestep
        # For a neuron to spike (threshold=0.5), need: sum(w_i * s_i) > 0.5
        # With ~470 active inputs, need avg weight > 0.5/470 ≈ 0.001
        # But we want more reliable spiking, so use higher initialization.
        #
        # Strategy: Initialize weights to be proportional to 1/sqrt(expected_active_inputs)
        # instead of 1/sqrt(input_dim), and add a baseline
        expected_active = input_dim * 0.5  # ~50% input spikes expected
        scale = 1.0 / np.sqrt(expected_active)
        self.W = nn.Parameter(torch.rand(input_dim, hidden_size) * scale + scale * 0.5)  # range [0.5*scale, 1.5*scale]
        
        # LIF neuron for hidden layer with lower threshold
        self.lif = neuron.LIFNode(v_threshold=v_threshold, tau=2.0)
    
    def forward(self, x_t):
        """
        Args:
            x_t: [B, D] binary spikes at time t
        
        Returns:
            s: [B, H] output spikes
            I: [B, H] pre-activation
        """
        I = x_t @ self.W  # [B, H]
        s = self.lif(I)  # spike output [B, H]
        return s, I
    
    def reset(self):
        """Reset LIF neuron state."""
        self.lif.reset()


# -------------------------
# STDP Updater for Fully-Connected Networks
# -------------------------
class STDPUpdater:
    """Applies STDP updates to fully-connected weights using spike traces."""
    
    def __init__(self, model: SimpleSNN_STDP, A_plus=0.01, A_minus=0.012, 
                 tau_pre=20., tau_post=20., w_min=0.0, w_max=1.0):
        """
        Args:
            model: SimpleSNN_STDP instance
            A_plus: LTP magnitude
            A_minus: LTD magnitude
            tau_pre: pre-synaptic trace decay time constant
            tau_post: post-synaptic trace decay time constant
            w_min: minimum weight bound
            w_max: maximum weight bound
        """
        self.model = model
        self.A_plus = A_plus
        self.A_minus = A_minus
        self.tau_pre = tau_pre
        self.tau_post = tau_post
        self.w_min = w_min
        self.w_max = w_max
        self.pre_trace = None
        self.post_trace = None
    
    def init_traces(self, batch_size, input_dim, hidden_size, device):
        """Initialize spike traces."""
        D = getattr(self.model, 'patch_dim', input_dim)
        self.pre_trace = torch.zeros(D, device=device)
        self.post_trace = torch.zeros(hidden_size, device=device)

    def decay_traces(self, dt=1.0):
        """Decay traces exponentially."""
        alpha_pre = np.exp(-dt / self.tau_pre)
        alpha_post = np.exp(-dt / self.tau_post)
        self.pre_trace *= alpha_pre
        self.post_trace *= alpha_post

    def update_traces_on_spikes(self, x_t, s_t):
        """
        Update traces based on spike activity.

        Args:
            x_t: [B, D] pre-synaptic spikes
            s_t: [B, H] post-synaptic spikes
        """
        x_eff = getattr(self.model, '_patches_avg', None)
        if x_eff is None:
            x_eff = x_t
        pre_counts = x_eff.sum(dim=0)  # [K] or [D]
        post_counts = s_t.sum(dim=0)   # [H]
        B = max(1, x_t.shape[0])
        self.pre_trace += pre_counts / B
        self.post_trace += post_counts / B

    def apply_stdp_batch(self, x_t, s_t):
        """
        Apply batch-averaged multiplicative STDP updates (Diehl & Cook 2015).

        Multiplicative rule prevents weight saturation by scaling updates
        by distance from weight bounds:
          LTP: dW = A+ * pre_trace * post_spike * (w_max - W)
          LTD: dW = A- * pre_spike * post_trace * (W - w_min)

        Args:
            x_t: [B, D] pre-synaptic spikes
            s_t: [B, H] post-synaptic spikes
        """
        W = self.model.W  # [D, H] or [K, n_filters] for CNN
        x_eff = getattr(self.model, '_patches_avg', None)
        if x_eff is None:
            x_eff = x_t
        pre_spike_avg = x_eff.mean(dim=0)  # [K] or [D]
        post_spike_avg = s_t.mean(dim=0)   # [H]

        # LTP: potentiation proportional to pre_trace when post spikes
        delta_w_plus = self.A_plus * (self.pre_trace.unsqueeze(1) * post_spike_avg.unsqueeze(0))

        # LTD: depression proportional to post_trace when pre spikes
        delta_w_minus = self.A_minus * (pre_spike_avg.unsqueeze(1) * self.post_trace.unsqueeze(0))

        with torch.no_grad():
            # Multiplicative STDP (Diehl & Cook 2015)
            # LTP scales with (w_max - W): strong for small weights, weak near ceiling
            # LTD scales with (W - w_min): strong for large weights, weak near floor
            W += delta_w_plus * (self.w_max - W)
            W -= delta_w_minus * (W - self.w_min)
            clamp_weights(W, self.w_min, self.w_max)


# -------------------------
# Surrogate Gradient Models (activation-based)
# -------------------------
class SurrogateMLP(base.MemoryModule):
    """MLP with surrogate gradient LIF neurons."""
    
    def __init__(self, input_dim, hidden_size, num_classes, v_threshold=1.0, tau=2.0):
        """
        Args:
            input_dim: input dimension (flattened)
            hidden_size: hidden layer size
            num_classes: number of output classes
            v_threshold: LIF threshold voltage
            tau: LIF time constant
        """
        super().__init__()
        self.input_dim = input_dim
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.fc1 = nn.Linear(input_dim, hidden_size)
        self.lif1 = neuron.LIFNode(tau=tau, v_threshold=v_threshold, 
                      surrogate_function=surrogate.ATan())
        self.fc2 = nn.Linear(hidden_size, num_classes)
        # Note: No LIF on output - cross-entropy needs continuous logits
    
    def forward(self, x):
        """
        Args:
            x: [B, C, H, W] or [B, D]
        
        Returns:
            output: [B, num_classes] logits (membrane potential, NOT spikes)
        """
        if x.dim() == 4:
            x = x.flatten(1)
        x = self.fc1(x)
        x = self.lif1(x)
        x = self.fc2(x)
        return x
    
    def reset(self):
        """Reset LIF neuron states."""
        self.lif1.reset()


class SurrogateCNNSimple(base.MemoryModule):
    """
    Simple single-layer CNN with surrogate gradient LIF neurons.
    
    This matches the architecture used in saved checkpoints:
    - Single Conv2d layer with 32 filters, 7x7 kernel
    - Global average pooling
    - Linear readout
    
    Used for loading legacy checkpoints with simple architecture.
    """
    
    def __init__(self, in_channels, num_classes, v_threshold=1.0, tau=2.0, 
                 kernel_size=7, stride=2, padding=0, out_maps=32):
        """
        Args:
            in_channels: input channels (1 for MNIST, 3 for CIFAR)
            num_classes: number of output classes
            v_threshold: LIF threshold voltage
            tau: LIF time constant
            kernel_size: convolution kernel size (default 7, matches STDP)
            stride: convolution stride (default 2)
            padding: convolution padding (default 0)
            out_maps: number of output feature maps (default 32)
        """
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.out_maps = out_maps
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.tau = tau
        self.v_threshold = v_threshold
        
        # Simple architecture: Conv -> LIF -> Global Avg Pool -> FC
        self.conv1 = nn.Conv2d(in_channels, out_maps, kernel_size=kernel_size, 
                               stride=stride, padding=padding)
        self.lif1 = neuron.LIFNode(tau=tau, v_threshold=v_threshold, 
                                   surrogate_function=surrogate.ATan())
        
        # Alias for compatibility
        self.conv = self.conv1
        self.lif_conv = self.lif1
        
        # Linear readout (uses global average pooling)
        self.fc = nn.Linear(out_maps, num_classes)
    
    def forward_conv(self, x):
        """
        Compute convolution compatible with ConvSTDPModel interface.
        
        Args:
            x: [B, C, H, W] input spikes
        
        Returns:
            out: [B, out_maps, L] pre-activation (flattened spatial)
            patches: [B, K, L] unfolded patches (for compatibility)
        """
        patches = F.unfold(x, kernel_size=self.kernel_size, stride=self.stride, 
                           padding=self.padding)
        conv_out = self.conv1(x)
        B, C, H, W = conv_out.shape
        out = conv_out.view(B, C, H * W)
        return out, patches
    
    def lif_forward(self, I, H_out, W_out):
        """
        Generate spikes using LIF neuron, compatible with ConvSTDPModel interface.
        """
        B, out, L = I.shape
        I_spatial = I.view(B, out, H_out, W_out)
        s = self.lif1(I_spatial)
        return s, I_spatial
    
    def forward(self, x):
        """
        Args:
            x: [B, C, H, W]
        
        Returns:
            output: [B, num_classes] logits
        """
        x = self.conv1(x)
        x = self.lif1(x)
        # Global average pooling
        x = x.mean(dim=(2, 3))
        x = self.fc(x)
        return x
    
    def reset(self):
        """Reset LIF neuron states."""
        self.lif1.reset()


class SurrogateCNN(base.MemoryModule):
    """CNN with surrogate gradient LIF neurons - deeper architecture for better learning."""
    
    def __init__(self, in_channels, num_classes, v_threshold=1.0, tau=2.0, 
                 kernel_size=3, stride=1, padding=1, out_maps=64):
        """
        Args:
            in_channels: input channels (1 for MNIST, 3 for CIFAR)
            num_classes: number of output classes
            v_threshold: LIF threshold voltage
            tau: LIF time constant
            kernel_size: convolution kernel size (default 3)
            stride: convolution stride (default 1)
            padding: convolution padding (default 1)
            out_maps: number of output feature maps (default 64)
        """
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.out_maps = out_maps
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.tau = tau
        self.v_threshold = v_threshold
        
        # Deeper architecture: Conv -> LIF -> Conv -> LIF -> Conv -> LIF -> Pool -> FC
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1)
        self.lif1 = neuron.LIFNode(tau=tau, v_threshold=v_threshold, 
                         surrogate_function=surrogate.ATan())
        
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)  # Downsample
        self.lif2 = neuron.LIFNode(tau=tau, v_threshold=v_threshold, 
                         surrogate_function=surrogate.ATan())
        
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1)  # Downsample
        self.lif3 = neuron.LIFNode(tau=tau, v_threshold=v_threshold, 
                         surrogate_function=surrogate.ATan())
        
        # Aliases for compatibility with analysis scripts (point to first layer)
        self.conv = self.conv1
        self.lif_conv = self.lif1
        
        # Linear readout layer (uses global average pooling)
        self.fc = nn.Linear(256, num_classes)
        # Note: No LIF on output - cross-entropy needs continuous logits
    
    def forward_conv(self, x):
        """
        Compute first convolution compatible with ConvSTDPModel interface.
        
        Args:
            x: [B, C, H, W] input spikes
        
        Returns:
            out: [B, out_maps, L] pre-activation (flattened spatial)
            patches: [B, K, L] unfolded patches (for compatibility)
        """
        # Extract patches for compatibility with STDP analysis (from first layer)
        patches = F.unfold(x, kernel_size=3, stride=1, padding=1)
        
        # Compute first convolution only (for analysis compatibility)
        conv_out = self.conv1(x)  # [B, 64, H, W]
        B, C, H, W = conv_out.shape
        
        # Flatten spatial dimensions: [B, 64, H*W]
        out = conv_out.view(B, C, H * W)
        
        return out, patches
    
    def lif_forward(self, I, H_out, W_out):
        """
        Generate spikes using first LIF neuron, compatible with ConvSTDPModel interface.
        
        Args:
            I: [B, out_maps, L] pre-activation (flattened spatial)
            H_out: output height
            W_out: output width
        
        Returns:
            s: [B, out_maps, H_out, W_out] spikes
            V: [B, out_maps, H_out, W_out] membrane potential (pre-activation reshaped)
        """
        B, out, L = I.shape
        I_spatial = I.view(B, out, H_out, W_out)
        s = self.lif1(I_spatial)  # [B, 64, H_out, W_out]
        return s, I_spatial
    
    def forward(self, x):
        """
        Args:
            x: [B, C, H, W]
        
        Returns:
            output: [B, num_classes] logits (membrane potential, NOT spikes)
        """
        # Layer 1: Conv -> LIF (keeps spatial dimensions with padding=1)
        x = self.conv1(x)          # [B, 64, H, W]
        x = self.lif1(x)
        
        # Layer 2: Conv -> LIF (downsamples by 2)
        x = self.conv2(x)          # [B, 128, H/2, W/2]
        x = self.lif2(x)
        
        # Layer 3: Conv -> LIF (downsamples by 2)
        x = self.conv3(x)          # [B, 256, H/4, W/4]
        x = self.lif3(x)
        
        # Global average pooling across spatial dimensions
        x = x.mean(dim=(2, 3))     # [B, 256]
        
        # Linear readout - output membrane potential directly (no LIF)
        # This is critical for classification: cross-entropy needs continuous logits
        x = self.fc(x)             # [B, num_classes]
        return x
    
    def reset(self):
        """Reset LIF neuron states."""
        self.lif1.reset()
        self.lif2.reset()
        self.lif3.reset()


# -------------------------
# Intrinsic Plasticity (Adaptive Thresholds) for Homeostasis
# -------------------------
class IntrinsicPlasticityLIF(nn.Module):
    """
    LIF neuron with Intrinsic Plasticity (adaptive thresholds).
    
    Implements homeostatic regulation by adjusting neuron thresholds to maintain
    target firing rates, preventing activity collapse in STDP networks.
    
    Reference: 
    - Triesch (2007) "Synergies Between Intrinsic and Synaptic Plasticity"
    - Zenke et al. (2017) "Continual Learning Through Synaptic Intelligence"
    """
    
    def __init__(self, num_neurons, v_threshold_init=0.5, tau=2.0,
                 target_rate=0.05, eta_ip=0.01, v_th_min=0.2, v_th_max=15.0,
                 lateral_inhibition_k=None):
        """
        Args:
            num_neurons: number of neurons (for per-neuron thresholds)
            v_threshold_init: initial voltage threshold
            tau: membrane time constant
            target_rate: target firing rate (fraction of timesteps spiking)
            eta_ip: intrinsic plasticity learning rate
            v_th_min: minimum threshold bound
            v_th_max: maximum threshold bound (must exceed expected input current
                      for thresholds to effectively regulate firing)
            lateral_inhibition_k: if set, apply per-sample lateral inhibition in
                the forward pass — among neurons that crossed threshold this
                timestep, only the top-k by membrane potential actually fire.
                Losers keep their membrane (gentle inhibition; they may win on
                the next timestep). This is the canonical Diehl & Cook 2015
                forward-pass WTA and is necessary for STDP to learn distinct
                per-class prototypes. Default None = no lateral inhibition
                (legacy behaviour).
        """
        super().__init__()
        self.num_neurons = num_neurons
        self.tau = tau
        self.target_rate = target_rate
        self.eta_ip = eta_ip
        self.v_th_min = v_th_min
        self.v_th_max = v_th_max
        self.lateral_inhibition_k = lateral_inhibition_k
        
        # Per-neuron learnable thresholds
        self.v_threshold = nn.Parameter(
            torch.ones(num_neurons) * v_threshold_init, requires_grad=False
        )
        
        # Membrane potential state
        self.register_buffer('v', torch.zeros(1, num_neurons))
        
        # Running estimate of firing rates for adaptation
        self.register_buffer('firing_rate_estimate', torch.ones(num_neurons) * target_rate)
        self.rate_tau = 0.5  # EMA coefficient — fast response to rate changes
        
        # Accumulate firing rates across timesteps, update thresholds once per batch
        self.register_buffer('_batch_rate_accum', torch.zeros(num_neurons))
        self._batch_steps = 0
    
    def forward(self, I):
        """
        Process input current and generate spikes.
        
        Args:
            I: [B, num_neurons] input current
        
        Returns:
            s: [B, num_neurons] output spikes (0 or 1)
        """
        B = I.shape[0]
        
        # Reinitialize state if batch size changed (handles train->eval transitions)
        if self.v.shape[0] != B:
            self.v = torch.zeros(B, self.num_neurons, device=I.device, dtype=I.dtype)
        
        # LIF dynamics: V(t+1) = V(t) * decay + I(t)
        decay = np.exp(-1.0 / self.tau)
        self.v = self.v * decay + I

        # Candidate spikes (those that crossed threshold this timestep)
        s = (self.v >= self.v_threshold.unsqueeze(0)).float()

        # Per-sample lateral inhibition (Diehl & Cook 2015): cap spikes per
        # timestep at top-k neurons (by membrane potential). Losers keep their
        # membrane potential — they have not been "reset" by spiking — so they
        # accumulate further input and may win the next timestep. Winners are
        # reset by the (1 - s) line below.
        if (self.lateral_inhibition_k is not None
                and self.lateral_inhibition_k < self.num_neurons):
            k = max(1, int(self.lateral_inhibition_k))
            # Score = membrane potential where the neuron crossed threshold,
            # -inf elsewhere so they cannot win the WTA.
            neg_inf = torch.full_like(self.v, float('-inf'))
            scores = torch.where(s > 0, self.v, neg_inf)
            _, topk_idx = scores.topk(k, dim=1)
            wta = torch.zeros_like(s)
            wta.scatter_(1, topk_idx, 1.0)
            # AND with the original spike mask: only neurons that both (a)
            # crossed threshold and (b) were among the top-k actually spike.
            s = s * wta

        # Reset spiking neurons
        self.v = self.v * (1 - s)

        return s
    
    def update_thresholds(self, spikes):
        """
        Accumulate firing rates per timestep. Call flush_ip() after the full
        T-timestep forward pass to apply a single threshold update per batch.
        
        Args:
            spikes: [B, num_neurons] spike tensor from current timestep
        """
        with torch.no_grad():
            current_rate = spikes.mean(dim=0)  # [num_neurons]
            self._batch_rate_accum += current_rate
            self._batch_steps += 1
    
    def flush_ip(self):
        """
        Apply one IP threshold update using the mean firing rate accumulated
        across all timesteps since the last flush. Should be called once per
        batch (after the T-timestep loop).
        """
        if self._batch_steps == 0:
            return
        with torch.no_grad():
            avg_rate = self._batch_rate_accum / self._batch_steps
            
            # Update EMA of firing rate
            self.firing_rate_estimate = (
                self.rate_tau * self.firing_rate_estimate +
                (1 - self.rate_tau) * avg_rate
            )
            
            # IP rule: adjust threshold based on rate error
            # If firing too much -> increase threshold
            # If firing too little -> decrease threshold
            rate_error = avg_rate - self.target_rate
            self.v_threshold.data += self.eta_ip * rate_error
            
            # Clamp thresholds to valid range
            self.v_threshold.data.clamp_(self.v_th_min, self.v_th_max)
            
            # Reset accumulators
            self._batch_rate_accum.zero_()
            self._batch_steps = 0
    
    def reset(self):
        """Reset membrane potential state."""
        self.v = torch.zeros_like(self.v)
    
    def get_threshold_stats(self):
        """Return threshold statistics for monitoring."""
        return {
            'mean': self.v_threshold.mean().item(),
            'std': self.v_threshold.std().item(),
            'min': self.v_threshold.min().item(),
            'max': self.v_threshold.max().item(),
            'firing_rate_mean': self.firing_rate_estimate.mean().item(),
        }
    
    def get_threshold_distribution(self):
        """
        Return detailed threshold distribution for logging.
        
        Returns:
            dict with percentiles, histogram bins, and firing rate distribution
        """
        th = self.v_threshold.detach().cpu().numpy()
        fr = self.firing_rate_estimate.detach().cpu().numpy()
        
        # Percentiles for thresholds
        percentiles = [0, 10, 25, 50, 75, 90, 100]
        th_percentiles = np.percentile(th, percentiles)
        fr_percentiles = np.percentile(fr, percentiles)
        
        # Count neurons in different threshold ranges
        at_min = (th <= self.v_th_min + 0.01).sum()
        at_max = (th >= self.v_th_max - 0.01).sum()
        
        # Count dead/saturated neurons
        dead_neurons = (fr < 1e-6).sum()
        saturated_neurons = (fr > 0.5).sum()
        
        return {
            'th_percentiles': dict(zip([f'p{p}' for p in percentiles], th_percentiles.tolist())),
            'fr_percentiles': dict(zip([f'p{p}' for p in percentiles], fr_percentiles.tolist())),
            'neurons_at_min_th': int(at_min),
            'neurons_at_max_th': int(at_max),
            'dead_neurons': int(dead_neurons),
            'saturated_neurons': int(saturated_neurons),
            'total_neurons': len(th),
        }


class SimpleSNN_STDP_IP(nn.Module):
    """
    Single-layer fully-connected SNN with STDP learning and Intrinsic Plasticity.
    
    Combines STDP for weight adaptation with IP for threshold adaptation,
    preventing activity collapse especially on harder datasets like CIFAR-10.
    """
    
    def __init__(self, input_dim, hidden_size, v_threshold=0.5, target_rate=0.05,
                 eta_ip=0.1, v_th_min=0.2, v_th_max=15.0,
                 lateral_inhibition_k=None):
        """
        Args:
            input_dim: input dimension (flattened)
            hidden_size: number of hidden spiking neurons
            v_threshold: initial LIF threshold voltage
            target_rate: target firing rate for homeostasis (5% for sparse codes)
            eta_ip: intrinsic plasticity learning rate (0.1 for fast initial adaptation)
            v_th_min: minimum threshold bound
            v_th_max: maximum threshold bound (must exceed expected input current)
            lateral_inhibition_k: top-k cap on simultaneous spikes per sample per
                timestep (Diehl & Cook 2015 forward-pass WTA). See
                IntrinsicPlasticityLIF for details. Default None = disabled.
        """
        super().__init__()
        self.input_dim = input_dim
        self.hidden_size = hidden_size

        # Weight initialization (same as SimpleSNN_STDP)
        expected_active = input_dim * 0.5
        scale = 1.0 / np.sqrt(expected_active)
        self.W = nn.Parameter(torch.rand(input_dim, hidden_size) * scale + scale * 0.5)

        # LIF neuron with Intrinsic Plasticity
        self.lif = IntrinsicPlasticityLIF(
            num_neurons=hidden_size,
            v_threshold_init=v_threshold,
            tau=2.0,
            target_rate=target_rate,
            eta_ip=eta_ip,
            v_th_min=v_th_min,
            v_th_max=v_th_max,
            lateral_inhibition_k=lateral_inhibition_k,
        )
    
    def forward(self, x_t, update_ip=True):
        """
        Args:
            x_t: [B, D] binary spikes at time t
            update_ip: whether to update thresholds (False during eval)
        
        Returns:
            s: [B, H] output spikes
            I: [B, H] pre-activation current
        """
        I = x_t @ self.W  # [B, H]
        s = self.lif(I)   # spike output [B, H]
        
        # Update thresholds based on activity (homeostasis)
        if update_ip and self.training:
            self.lif.update_thresholds(s)
        
        return s, I
    
    def reset(self):
        """Reset LIF neuron state."""
        self.lif.reset()
    
    def flush_ip(self):
        """Apply accumulated IP threshold update (call once per batch after T timesteps)."""
        self.lif.flush_ip()
    
    def get_threshold_stats(self):
        """Return threshold statistics for monitoring."""
        return self.lif.get_threshold_stats()


class ConvSTDPModel_IP(nn.Module):
    """
    Convolutional STDP model with Intrinsic Plasticity (adaptive thresholds).
    
    Extends ConvSTDPModel with per-neuron threshold adaptation for homeostasis.
    """
    
    def __init__(self, in_channels, out_maps, kernel_size, stride=1, padding=0,
                 v_threshold=0.5, target_rate=0.1, eta_ip=0.01, 
                 v_th_min=0.2, v_th_max=2.0):
        """
        Args:
            in_channels: number of input channels (e.g., 1 for MNIST, 3 for CIFAR)
            out_maps: number of convolutional filters
            kernel_size: kernel size for convolution
            stride: stride for convolution
            padding: padding for convolution
            v_threshold: initial LIF threshold
            target_rate: target firing rate for homeostasis
            eta_ip: intrinsic plasticity learning rate
            v_th_min: minimum threshold bound
            v_th_max: maximum threshold bound
        """
        super().__init__()
        self.in_channels = in_channels
        self.out_maps = out_maps
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        
        # Store conv kernels as [out_maps, in_channels * kernel_size * kernel_size]
        K = in_channels * kernel_size * kernel_size
        self.W = nn.Parameter(torch.rand(out_maps, K) * 0.8 + 0.2)
        
        # LIF neuron with Intrinsic Plasticity (per-map thresholds)
        self.lif = IntrinsicPlasticityLIF(
            num_neurons=out_maps,
            v_threshold_init=v_threshold,
            tau=2.0,
            target_rate=target_rate,
            eta_ip=eta_ip,
            v_th_min=v_th_min,
            v_th_max=v_th_max
        )
        
        # Store spatial dimensions (set during forward pass)
        self.H_out = None
        self.W_out = None
    
    def forward_conv(self, x):
        """
        Compute convolution using unfold operation.
        
        Args:
            x: [B, C, H, W] binary spikes
        
        Returns:
            out: [B, out_maps, L] pre-activation
            patches: [B, K, L] unfolded patches
        """
        patches = F.unfold(x, kernel_size=self.kernel_size, stride=self.stride, padding=self.padding)
        B, K, L = patches.shape
        
        Wt = self.W.t()  # [K, out_maps]
        out = torch.matmul(patches.permute(0, 2, 1), Wt)  # [B, L, out_maps]
        out = out.permute(0, 2, 1)  # [B, out_maps, L]
        
        return out, patches
    
    def lif_forward(self, I, H_out, W_out, update_ip=True):
        """
        Generate spikes using LIF neuron with adaptive thresholds.
        
        Args:
            I: [B, out_maps, L] pre-activation
            H_out: output height
            W_out: output width
            update_ip: whether to update thresholds
        
        Returns:
            s: [B, out_maps, H_out, W_out] spikes
            V: [B, out_maps, H_out, W_out] membrane potential
        """
        B, out, L = I.shape
        self.H_out = H_out
        self.W_out = W_out
        
        # Process each spatial location through LIF (with per-map thresholds)
        # Average activation across spatial locations for threshold adaptation
        I_avg = I.mean(dim=2)  # [B, out_maps]
        
        # Use averaged input for threshold update
        # But generate spikes using full spatial input
        I_spatial = I.view(B, out, H_out, W_out)
        
        # Expand thresholds for spatial dimensions
        threshold_spatial = self.lif.v_threshold.view(1, out, 1, 1)
        
        # Simple threshold-based spiking for spatial
        s = (I_spatial >= threshold_spatial).float()
        
        # Update thresholds based on average activity
        if update_ip and self.training:
            s_avg = s.mean(dim=(2, 3))  # [B, out_maps]
            self.lif.update_thresholds(s_avg)
        
        return s, I_spatial
    
    def reset(self):
        """Reset LIF neuron state."""
        self.lif.reset()
    
    def get_threshold_stats(self):
        """Return threshold statistics for monitoring."""
        return self.lif.get_threshold_stats()


# -------------------------
# STDP Updater with Intrinsic Plasticity Support
# -------------------------
class STDPUpdater_IP:
    """
    STDP updater that works with models having Intrinsic Plasticity.
    Uses multiplicative STDP rule (Diehl & Cook 2015) for weight stability.
    Same interface as STDPUpdater but aware of adaptive threshold models.
    """
    
    def __init__(self, model, A_plus=0.05, A_minus=0.055,
                 tau_pre=20., tau_post=20., w_min=0.0, w_max=1.0,
                 k_wta=None):
        """
        Args:
            model: SimpleSNN_STDP_IP or similar model
            A_plus: LTP magnitude
            A_minus: LTD magnitude
            tau_pre: pre-synaptic trace decay time constant
            tau_post: post-synaptic trace decay time constant
            w_min: minimum weight bound
            w_max: maximum weight bound
            k_wta: if set, only the top-k neurons by firing rate receive LTP
                   per batch (Winner-Take-All competition). Forces neurons to
                   specialise for different input patterns, preventing weight
                   collapse to effective_rank=1.
        """
        self.model = model
        self.A_plus = A_plus
        self.A_minus = A_minus
        self.tau_pre = tau_pre
        self.tau_post = tau_post
        self.w_min = w_min
        self.w_max = w_max
        self.k_wta = k_wta
        self.pre_trace = None
        self.post_trace = None
    
    def init_traces(self, batch_size, input_dim, hidden_size, device):
        """Initialize spike traces."""
        self.pre_trace = torch.zeros(input_dim, device=device)
        self.post_trace = torch.zeros(hidden_size, device=device)
    
    def decay_traces(self, dt=1.0):
        """Decay traces exponentially."""
        alpha_pre = np.exp(-dt / self.tau_pre)
        alpha_post = np.exp(-dt / self.tau_post)
        self.pre_trace *= alpha_pre
        self.post_trace *= alpha_post
    
    def update_traces_on_spikes(self, x_t, s_t):
        """Update traces based on spike activity."""
        pre_counts = x_t.sum(dim=0)
        post_counts = s_t.sum(dim=0)
        B = max(1, x_t.shape[0])
        self.pre_trace += pre_counts / B
        self.post_trace += post_counts / B
    
    def apply_stdp_batch(self, x_t, s_t):
        """Apply batch-averaged multiplicative STDP updates (Diehl & Cook 2015).

        WTA competition (if k_wta is set): only the top-k neurons by average
        firing rate receive LTP this batch. All neurons still receive LTD, so
        losers are gradually weakened. This breaks the weight symmetry that
        causes effective_rank collapse.
        """
        W = self.model.W
        pre_spike_avg  = x_t.mean(dim=0)   # [D]
        post_spike_avg = s_t.mean(dim=0)   # [H]

        # WTA mask: only winners potentiate
        if self.k_wta is not None and self.k_wta < post_spike_avg.shape[0]:
            k = max(1, self.k_wta)
            topk_thresh = post_spike_avg.topk(k).values[-1]
            wta_mask = (post_spike_avg >= topk_thresh).float()
            post_ltp = post_spike_avg * wta_mask
        else:
            post_ltp = post_spike_avg

        delta_w_plus  = self.A_plus  * (self.pre_trace.unsqueeze(1) * post_ltp.unsqueeze(0))
        delta_w_minus = self.A_minus * (pre_spike_avg.unsqueeze(1)  * self.post_trace.unsqueeze(0))

        with torch.no_grad():
            W += delta_w_plus  * (self.w_max - W)
            W -= delta_w_minus * (W - self.w_min)
            clamp_weights(W, self.w_min, self.w_max)


class STDPUpdaterPerSample:
    """
    Per-sample, per-timestep multiplicative STDP with per-sample WTA.

    The original ``STDPUpdater_IP`` averages pre/post traces over the whole
    minibatch before applying the update. With B=2048 random images that
    averaging collapses both factors of the outer product to a featureless
    "mean image / mean rate" vector — every neuron then receives essentially
    the same update direction every step, so the weight matrix stays rank-1
    (effective_rank≈1, every neuron identical). See the diagnostic in
    paper_experiments/exp1_scaling.

    This updater keeps traces per-sample ([B, D] / [B, H]) and computes the
    weight update as the *sum of B per-sample outer products* (then /B for
    magnitude parity). WTA selects the top-k neurons **per sample, per
    timestep** — different samples elect different winners, breaking the
    symmetry that drives the rank-1 collapse.
    """

    def __init__(self, model, A_plus=0.05, A_minus=0.055,
                 tau_pre=20., tau_post=20., w_min=0.0, w_max=1.0,
                 k_wta=None):
        self.model = model
        self.A_plus = A_plus
        self.A_minus = A_minus
        self.tau_pre = tau_pre
        self.tau_post = tau_post
        self.w_min = w_min
        self.w_max = w_max
        self.k_wta = k_wta
        self.pre_trace = None
        self.post_trace = None

    def init_traces(self, batch_size, input_dim, hidden_size, device):
        # CNN models set model.patch_dim = K < input_dim; use K for pre trace.
        D = getattr(self.model, 'patch_dim', input_dim)
        self.pre_trace  = torch.zeros(batch_size, D,           device=device)
        self.post_trace = torch.zeros(batch_size, hidden_size, device=device)

    def decay_traces(self, dt=1.0):
        alpha_pre  = float(np.exp(-dt / self.tau_pre))
        alpha_post = float(np.exp(-dt / self.tau_post))
        self.pre_trace.mul_(alpha_pre)
        self.post_trace.mul_(alpha_post)

    def update_traces_on_spikes(self, x_t, s_t):
        # CNN models cache spatially-averaged patches; use those instead of x_t.
        x_eff = getattr(self.model, '_patches_avg', None)
        if x_eff is None:
            x_eff = x_t
        self.pre_trace  += x_eff
        self.post_trace += s_t

    def apply_stdp_batch(self, x_t, s_t):
        """Per-sample, per-timestep multiplicative STDP update.

        LTP at post-spike, LTD at pre-spike (Diehl & Cook 2015 multiplicative
        rule), but with per-sample traces and per-sample WTA so that:
          * different samples drive different neurons → matrix rank > 1,
          * neurons that never win on any sample still receive LTD pressure
            and slowly lose strength, leaving room for symmetry breaking.
        """
        W = self.model.W                 # [D, H] or [K, n_filters] for CNN
        B, H = s_t.shape

        # Per-sample WTA: rank neurons by their post-trace within each sample,
        # take top-k, intersect with neurons that actually spiked this step.
        if self.k_wta is not None and self.k_wta < H:
            k = max(1, self.k_wta)
            _, topk_idx = self.post_trace.topk(k, dim=1)
            wta_mask = torch.zeros_like(self.post_trace)
            wta_mask.scatter_(1, topk_idx, 1.0)
            s_ltp = s_t * wta_mask
        else:
            s_ltp = s_t

        # CNN: use cached patch representation instead of full flattened x_t.
        x_eff = getattr(self.model, '_patches_avg', None)
        if x_eff is None:
            x_eff = x_t

        with torch.no_grad():
            # ΔW_plus[d,h]  = A+ · mean_b ( pre_trace[b,d] · s_ltp[b,h] )
            delta_plus  = self.A_plus  * (self.pre_trace.t() @ s_ltp)         / B
            # ΔW_minus[d,h] = A- · mean_b ( x_eff[b,d]      · post_trace[b,h] )
            delta_minus = self.A_minus * (x_eff.t()          @ self.post_trace) / B
            W += delta_plus  * (self.w_max - W)
            W -= delta_minus * (W - self.w_min)
            clamp_weights(W, self.w_min, self.w_max)
