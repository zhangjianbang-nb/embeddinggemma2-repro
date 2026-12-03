"""USM/Conformer audio tower (Gemma 4 audio encoder).

Architecture (Section 2.1): two stride-2 convolutional subsampling layers
followed by twelve Conformer layers.  Audio is fed as 128-bin log-mel
spectrograms at 16 kHz with a 20 ms window and 10 ms hop; the 2x2 conv
subsampling yields one soft token per 40 ms, i.e. 25 tokens per second.
The public checkpoint stores calibrated clamp ranges for every linear layer
(``input_min``/``input_max``/... buffers); we keep them as persistent buffers.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import AudioConfig
from .norm import ACT2FN, ClippableLinear, RMSNorm


class AudioSubSampleConvProjectionLayer(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, norm_eps: float):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=(3, 3), stride=(2, 2), padding=1, bias=False)
        self.norm = nn.LayerNorm(out_channels, eps=norm_eps, elementwise_affine=True, bias=False)
        self.act = nn.ReLU()

    def forward(self, hidden_states: torch.Tensor, mask: Optional[torch.Tensor] = None):
        if mask is not None:
            mask = mask.to(device=hidden_states.device)
            hidden_states = hidden_states * mask[:, None, :, None]
        hidden_states = self.conv(hidden_states.to(self.conv.weight.dtype))
        hidden_states = self.act(
            self.norm(hidden_states.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()
        )
        if mask is not None:
            mask = mask[:, ::2]
        return hidden_states, mask


class AudioSubSampleConvProjection(nn.Module):
    def __init__(self, config: AudioConfig):
        super().__init__()
        self.layer0 = AudioSubSampleConvProjectionLayer(
            in_channels=1,
            out_channels=config.subsampling_conv_channels[0],
            norm_eps=config.rms_norm_eps,
        )
        self.layer1 = AudioSubSampleConvProjectionLayer(
            in_channels=config.subsampling_conv_channels[0],
            out_channels=config.subsampling_conv_channels[1],
            norm_eps=config.rms_norm_eps,
        )
        proj_input_dim = (config.subsampling_conv_channels[0] // 4) * config.subsampling_conv_channels[1]
        self.input_proj_linear = nn.Linear(proj_input_dim, config.hidden_size, bias=False)

    def forward(
        self,
        input_features: torch.Tensor,
        input_features_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden_states = input_features.unsqueeze(1)  # [B, 1, T, F]
        hidden_states, mask = self.layer0(hidden_states, input_features_mask)
        hidden_states, mask = self.layer1(hidden_states, mask)

        batch_size, _, seq_len, _ = hidden_states.shape
        hidden_states = hidden_states.permute(0, 2, 3, 1).contiguous().reshape(batch_size, seq_len, -1)
        return self.input_proj_linear(hidden_states), mask


class AudioRelPositionalEncoding(nn.Module):
    """Sinusoidal relative positional encoding (context size 24, 13 positions)."""

    def __init__(self, config: AudioConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.context_size = (
            config.attention_chunk_size + config.attention_context_left - 1 + config.attention_context_right
        )
        num_timescales = self.hidden_size // 2
        min_timescale, max_timescale = 1.0, 10_000.0
        log_increment = math.log(max_timescale / min_timescale) / max(num_timescales - 1, 1)
        inv_timescales = min_timescale * torch.exp(torch.arange(num_timescales) * -log_increment)
        self.register_buffer("inv_timescales", inv_timescales.unsqueeze(0).unsqueeze(0), persistent=False)

    @torch.no_grad()
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        position_ids = torch.arange(self.context_size // 2, -1, -1, device=hidden_states.device)
        position_ids = position_ids[..., None]
        scaled_time = position_ids * self.inv_timescales.to(hidden_states.device)
        pos_embed = torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)], dim=-1)
        return pos_embed.to(dtype=hidden_states.dtype)


class AudioAttention(nn.Module):
    """Chunked local attention with relative position bias and logit soft-cap."""

    def __init__(self, config: AudioConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.attention_logits_soft_cap = config.attention_logit_cap
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.num_heads = config.num_attention_heads

        self.q_scale = (self.head_dim**-0.5) / math.log(2)
        self.k_scale = math.log(1 + math.e) / math.log(2)

        self.chunk_size = config.attention_chunk_size
        self.max_past_horizon = config.attention_context_left - 1
        self.max_future_horizon = config.attention_context_right
        self.context_size = self.chunk_size + self.max_past_horizon + self.max_future_horizon

        self.q_proj = ClippableLinear(
            config.hidden_size,
            self.num_heads * self.head_dim,
            use_clipped_linears=config.use_clipped_linears,
        )
        self.k_proj = ClippableLinear(
            config.hidden_size,
            self.num_heads * self.head_dim,
            use_clipped_linears=config.use_clipped_linears,
        )
        self.v_proj = ClippableLinear(
            config.hidden_size,
            self.num_heads * self.head_dim,
            use_clipped_linears=config.use_clipped_linears,
        )
        self.post = ClippableLinear(
            config.hidden_size,
            config.hidden_size,
            use_clipped_linears=config.use_clipped_linears,
        )
        self.relative_k_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.per_dim_scale = nn.Parameter(torch.zeros(self.head_dim))

    def _convert_to_block(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, num_heads, head_dim = hidden_states.shape
        num_blocks = (seq_len + self.chunk_size - 1) // self.chunk_size
        pad = num_blocks * self.chunk_size - seq_len
        hidden_states = F.pad(hidden_states, (0, 0, 0, 0, 0, pad))
        return hidden_states.reshape(batch_size, num_blocks, self.chunk_size, num_heads, head_dim).contiguous()

    def _extract_block_context(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, num_heads, head_dim = hidden_states.shape
        hidden_states = F.pad(
            hidden_states,
            (0, 0, 0, 0, self.max_past_horizon, self.max_future_horizon + self.chunk_size - 1),
        )
        hidden_states = hidden_states.unfold(1, self.context_size, self.chunk_size)
        hidden_states = torch.movedim(hidden_states, -1, 2)
        return hidden_states.contiguous()

    def _rel_shift(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, num_heads, num_blocks, block_size, position_length = x.shape
        context_size = self.context_size
        x = F.pad(x, (0, context_size + 1 - position_length))
        x = x.view(batch_size, num_heads, num_blocks, block_size * (context_size + 1))
        x = x[..., : block_size * context_size]
        return x.view(batch_size, num_heads, num_blocks, block_size, context_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size, seq_length, _ = hidden_states.shape
        hidden_shape = (batch_size, seq_length, self.num_heads, self.head_dim)

        query = self.q_proj(hidden_states).float().view(hidden_shape)
        key = self.k_proj(hidden_states).float().view(hidden_shape)
        value = self.v_proj(hidden_states).float().view(hidden_shape)

        query = query * self.q_scale * F.softplus(self.per_dim_scale)
        key = key * self.k_scale

        query = self._convert_to_block(query)
        key = self._extract_block_context(key)
        value = self._extract_block_context(value)
        num_blocks = query.shape[1]

        relative_key = self.relative_k_proj(position_embeddings)
        relative_key = relative_key.view(-1, self.num_heads, self.head_dim)
        relative_key = relative_key.to(dtype=query.dtype)

        queries = query.permute(0, 3, 1, 2, 4)
        matrix_ac = queries @ key.permute(0, 3, 1, 4, 2)

        queries_flat = queries.reshape(batch_size, self.num_heads, -1, self.head_dim)
        matrix_bd = queries_flat @ relative_key.permute(1, 2, 0)
        matrix_bd = matrix_bd.reshape(batch_size, self.num_heads, num_blocks, self.chunk_size, -1)
        matrix_bd = self._rel_shift(matrix_bd)

        attn_weights = matrix_ac + matrix_bd
        attn_weights = attn_weights / self.attention_logits_soft_cap
        attn_weights = torch.tanh(attn_weights)
        attn_weights = attn_weights * self.attention_logits_soft_cap

        if attention_mask is not None:
            attn_weights = attn_weights.masked_fill(
                attention_mask != 0, self.config.attention_invalid_logits_value
            )

        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(value.dtype)
        attn_output = attn_weights @ value.permute(0, 3, 1, 2, 4)
        attn_output = attn_output.permute(0, 2, 3, 1, 4).reshape(batch_size, num_blocks * self.chunk_size, -1)
        attn_output = attn_output[:, :seq_length].contiguous()
        return self.post(attn_output.to(hidden_states.dtype))


class AudioFeedForward(nn.Module):
    def __init__(self, config: AudioConfig):
        super().__init__()
        self.ffw_layer_1 = ClippableLinear(
            config.hidden_size, config.hidden_size * 4, use_clipped_linears=config.use_clipped_linears
        )
        self.ffw_layer_2 = ClippableLinear(
            config.hidden_size * 4, config.hidden_size, use_clipped_linears=config.use_clipped_linears
        )
        self.pre_layer_norm = RMSNorm(config.hidden_size)
        self.post_layer_norm = RMSNorm(config.hidden_size)
        self.act_fn = ACT2FN[config.hidden_act]
        self.gradient_clipping = config.gradient_clipping
        self.post_layer_scale = config.residual_weight

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gradient_clipping = min(self.gradient_clipping, torch.finfo(hidden_states.dtype).max)
        residual = hidden_states
        hidden_states = torch.clamp(hidden_states, -gradient_clipping, gradient_clipping)
        hidden_states = self.pre_layer_norm(hidden_states)
        hidden_states = self.ffw_layer_1(hidden_states)
        hidden_states = self.act_fn(hidden_states)
        hidden_states = self.ffw_layer_2(hidden_states)
        hidden_states = torch.clamp(hidden_states, -gradient_clipping, gradient_clipping)
        hidden_states = self.post_layer_norm(hidden_states)
        hidden_states = hidden_states * self.post_layer_scale
        return hidden_states + residual


class AudioCausalConv1d(nn.Conv1d):
    """Depthwise causal convolution (left padding only)."""

    @property
    def left_pad(self) -> int:
        effective_kernel = (self.kernel_size[0] - 1) * self.dilation[0] + 1
        return effective_kernel - self.stride[0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x, (self.left_pad, 0))
        return super().forward(x)


class AudioLightConv1d(nn.Module):
    def __init__(self, config: AudioConfig):
        super().__init__()
        self.linear_start = ClippableLinear(
            config.hidden_size, config.hidden_size * 2, use_clipped_linears=config.use_clipped_linears
        )
        self.linear_end = ClippableLinear(
            config.hidden_size, config.hidden_size, use_clipped_linears=config.use_clipped_linears
        )
        self.depthwise_conv1d = AudioCausalConv1d(
            in_channels=config.hidden_size,
            out_channels=config.hidden_size,
            kernel_size=config.conv_kernel_size,
            groups=config.hidden_size,
            bias=False,
        )
        self.pre_layer_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, with_scale=True)
        self.conv_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, with_scale=True)
        self.act_fn = ACT2FN[config.hidden_act]
        self.gradient_clipping = config.gradient_clipping

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.pre_layer_norm(hidden_states)
        hidden_states = self.linear_start(hidden_states)
        hidden_states = F.glu(hidden_states, dim=-1)
        hidden_states = self.depthwise_conv1d(hidden_states.transpose(1, 2)).transpose(1, 2)
        gradient_clipping = min(self.gradient_clipping, torch.finfo(hidden_states.dtype).max)
        hidden_states = torch.clamp(hidden_states, -gradient_clipping, gradient_clipping)
        hidden_states = self.conv_norm(hidden_states)
        hidden_states = self.act_fn(hidden_states)
        hidden_states = self.linear_end(hidden_states)
        return hidden_states + residual


class AudioLayer(nn.Module):
    """One Conformer block: FFN -> attention -> light conv -> FFN."""

    def __init__(self, config: AudioConfig, layer_idx: int):
        super().__init__()
        self.feed_forward1 = AudioFeedForward(config)
        self.feed_forward2 = AudioFeedForward(config)
        self.self_attn = AudioAttention(config, layer_idx)
        self.lconv1d = AudioLightConv1d(config)
        self.norm_pre_attn = RMSNorm(config.hidden_size)
        self.norm_post_attn = RMSNorm(config.hidden_size)
        self.norm_out = RMSNorm(config.hidden_size)
        self.gradient_clipping = config.gradient_clipping

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        position_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        gradient_clipping = min(self.gradient_clipping, torch.finfo(self.norm_pre_attn.weight.dtype).max)

        hidden_states = self.feed_forward1(hidden_states)
        residual = hidden_states
        hidden_states = torch.clamp(hidden_states, -gradient_clipping, gradient_clipping)
        hidden_states = self.norm_pre_attn(hidden_states)
        hidden_states = self.self_attn(hidden_states, position_embeddings, attention_mask)
        hidden_states = torch.clamp(hidden_states, -gradient_clipping, gradient_clipping)
        hidden_states = self.norm_post_attn(hidden_states)
        hidden_states = hidden_states + residual

        hidden_states = self.lconv1d(hidden_states)
        hidden_states = self.feed_forward2(hidden_states)
        hidden_states = torch.clamp(hidden_states, -gradient_clipping, gradient_clipping)
        hidden_states = self.norm_out(hidden_states)
        return hidden_states


class AudioModel(nn.Module):
    """Audio tower returning soft tokens and a valid-token mask."""

    def __init__(self, config: AudioConfig):
        super().__init__()
        self.config = config
        self.subsample_conv_projection = AudioSubSampleConvProjection(config)
        self.rel_pos_enc = AudioRelPositionalEncoding(config)
        self.layers = nn.ModuleList([AudioLayer(config, i) for i in range(config.num_hidden_layers)])
        self.output_proj = nn.Linear(config.hidden_size, config.output_proj_dims, bias=True)

    def _convert_4d_mask_to_blocked_5d(self, mask_4d: torch.Tensor) -> torch.Tensor:
        batch_size, _, seq_len, _ = mask_4d.shape
        device = mask_4d.device
        chunk_size = self.config.attention_chunk_size
        max_past = self.config.attention_context_left - 1
        max_future = self.config.attention_context_right
        num_blocks = (seq_len + chunk_size - 1) // chunk_size
        padded_seq_len = num_blocks * chunk_size
        pad_amount = padded_seq_len - seq_len

        min_dtype = torch.finfo(mask_4d.dtype).min
        mask_4d = F.pad(mask_4d, (0, pad_amount, 0, pad_amount), value=min_dtype)
        mask_5d = mask_4d.reshape(batch_size, 1, num_blocks, chunk_size, padded_seq_len)
        mask_5d = F.pad(mask_5d, (max_past, max_future), value=min_dtype)

        block_starts = torch.arange(num_blocks, device=device) * chunk_size
        offsets = torch.arange(chunk_size + max_past + max_future, device=device)
        kv_indices = block_starts[:, None] + offsets[None, :]
        kv_indices = kv_indices[None, None, :, None, :].expand(batch_size, 1, -1, chunk_size, -1)
        return mask_5d.gather(-1, kv_indices)

    def _build_mask(
        self,
        attention_mask: Optional[torch.Tensor],
        seq_len: int,
        dtype: torch.dtype,
        device: Optional[torch.device] = None,
    ):
        """Build the 4-D local-attention mask then convert it to 5-D blocks.

        The reference passes ``attention_context_left - 1`` as the left window
        size to its sliding-window mask helper, i.e. a query attends to itself
        and the previous ``attention_context_left - 2`` frames.
        """

        if attention_mask is None and self.config.attention_context_left <= 1 and self.config.attention_context_right == 0:
            return None
        if device is None:
            device = attention_mask.device if attention_mask is not None else torch.device("cpu")
        left = self.config.attention_context_left - 1
        right = self.config.attention_context_right
        q = torch.arange(seq_len, device=device)[:, None]
        kv = torch.arange(seq_len, device=device)[None, :]
        dist = q - kv
        valid = ((dist >= 0) & (dist < left)) | ((dist < 0) & (-dist < right))
        if attention_mask is not None:
            valid = valid[None] & attention_mask.to(device).bool()[:, None, :]
        additive = torch.zeros((*valid.shape[:-1], seq_len), dtype=dtype, device=device)
        additive = additive.masked_fill(~valid, torch.finfo(dtype).min)
        if attention_mask is not None:
            additive = additive[:, None, :, :]
        else:
            additive = additive[None, None, :, :]
        return self._convert_4d_mask_to_blocked_5d(additive)

    def forward(
        self,
        input_features: torch.Tensor,
        input_features_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden_states, output_mask = self.subsample_conv_projection(input_features, input_features_mask)
        position_embeddings = self.rel_pos_enc(hidden_states)
        attention_mask = self._build_mask(
            output_mask, hidden_states.shape[1], hidden_states.dtype, hidden_states.device
        )

        for layer in self.layers:
            hidden_states = layer(hidden_states, attention_mask, position_embeddings)

        hidden_states = self.output_proj(hidden_states)
        return hidden_states, output_mask


def log_mel_spectrogram(
    waveform: torch.Tensor,
    config: AudioConfig,
    mel_filters: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute the 128-bin log-mel spectrogram used by the audio tower.

    Args:
        waveform: ``[T]`` float tensor at 16 kHz (mono).
        mel_filters: optional ``[fft_length//2+1, feature_size]`` matrix.  When
            omitted, a HTK-scale triangular filterbank is constructed.

    Returns:
        ``[num_frames, feature_size]`` log-mel features (natural log, floor
        1e-3), matching the Gemma 4 feature extractor.
    """

    if waveform.ndim != 1:
        raise ValueError("waveform must be mono (1-D)")
    frame_length = config.frame_length
    hop_length = config.hop_length
    fft_length = config.fft_length

    # Semicausal padding: the first frame is centred at t=0.
    waveform = F.pad(waveform, (frame_length // 2, 0))
    # The reference uses a frame of length+1 and drops the extra sample for
    # the pre-emphasis path; with preemphasis=0 the extra sample is ignored.
    frames = waveform.unfold(0, frame_length + 1, hop_length)[:, :-1]

    # The official feature extractor computes the window, STFT and mel
    # projection in float64 on CPU.  Matching that precision keeps the log-mel
    # front-end numerically aligned (the logarithm amplifies small FFT
    # rounding differences near the mel floor).  Accelerators keep float32.
    work_dtype = torch.float64 if waveform.device.type == "cpu" else torch.float32
    window = (
        0.5
        - 0.5
        * torch.cos(
            2
            * math.pi
            * torch.arange(frame_length, dtype=torch.float64, device=waveform.device)
            / frame_length
        )
    ).to(torch.float32)
    # The reference multiplies the float32 frames by a float32 window, then
    # promotes to float64 inside NumPy's FFT.
    frames = frames.to(torch.float32) * window
    spectrum = torch.fft.rfft(frames.to(work_dtype), n=fft_length, dim=-1)
    magnitude = spectrum.abs()

    if mel_filters is None:
        mel_filters = mel_filter_bank(
            num_frequency_bins=fft_length // 2 + 1,
            num_mel_filters=config.feature_size,
            min_frequency=config.min_frequency,
            max_frequency=config.max_frequency,
            sampling_rate=config.sampling_rate,
            norm=None,
            mel_scale="htk",
            device=waveform.device,
            dtype=work_dtype,
        )
    mel = magnitude @ mel_filters.to(magnitude.dtype)
    return torch.log(mel + config.mel_floor).to(torch.float32)


def mel_filter_bank(
    num_frequency_bins: int,
    num_mel_filters: int,
    min_frequency: float,
    max_frequency: float,
    sampling_rate: int,
    norm: Optional[str] = None,
    mel_scale: str = "htk",
    device=None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build a triangular mel filterbank (HTK or Slaney scale).

    The triangles are constructed in float64 (matching the official feature
    extractor) and cast to ``dtype`` at the end.
    """

    def hz_to_mel(f):
        return 2595.0 * math.log10(1.0 + f / 700.0) if mel_scale == "htk" else f / (200.0 / 3)

    def mel_to_hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0) if mel_scale == "htk" else m * (200.0 / 3)

    all_freqs = torch.linspace(
        0, sampling_rate // 2, num_frequency_bins, device=device, dtype=torch.float64
    )
    m_min, m_max = hz_to_mel(min_frequency), hz_to_mel(max_frequency)
    m_pts = torch.linspace(m_min, m_max, num_mel_filters + 2, device=device, dtype=torch.float64)
    f_pts = torch.tensor(
        [mel_to_hz(float(m)) for m in m_pts], device=device, dtype=torch.float64
    )
    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts[None, :] - all_freqs[:, None]
    down = -slopes[:, :-2] / f_diff[:-1]
    up = slopes[:, 2:] / f_diff[1:]
    filters = torch.clamp(torch.minimum(down, up), min=0.0)
    if norm == "slaney":
        enorm = 2.0 / (f_pts[2 : num_mel_filters + 2] - f_pts[:num_mel_filters])
        filters = filters * enorm
    return filters.to(dtype)
