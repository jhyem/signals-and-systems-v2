
import torch
import torch.nn as nn


# ============================================================
# 1. Encoder
# ============================================================

class ConvBlock(nn.Module):
    """Conv2D + InstanceNorm + PReLU"""

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=(3, 3),
        stride=(1, 1),
        padding=(1, 1)
    ):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding
            ),
            nn.InstanceNorm2d(out_channels),
            nn.PReLU(out_channels)
        )

    def forward(self, x):
        return self.block(x)


class DilatedDenseLayer(nn.Module):
    """Dense connection + Dilated Convolution"""

    def __init__(self, in_channels, growth_rate, dilation):
        super().__init__()

        self.layer = nn.Sequential(
            nn.Conv2d(
                in_channels,
                growth_rate,
                kernel_size=3,
                padding=dilation,
                dilation=dilation
            ),
            nn.InstanceNorm2d(growth_rate),
            nn.PReLU(growth_rate)
        )

    def forward(self, x):
        new_features = self.layer(x)
        return torch.cat([x, new_features], dim=1)


class DilatedDenseNet(nn.Module):
    """Dilation rates: 1, 2, 4, 8"""

    def __init__(
        self,
        in_channels,
        growth_rate=16,
        dilation_rates=(1, 2, 4, 8)
    ):
        super().__init__()

        layers = []
        current_channels = in_channels

        for dilation in dilation_rates:
            layers.append(
                DilatedDenseLayer(
                    current_channels,
                    growth_rate,
                    dilation
                )
            )
            current_channels += growth_rate

        self.layers = nn.Sequential(*layers)
        self.out_channels = current_channels

    def forward(self, x):
        return self.layers(x)


class BiDecoNetEncoder(nn.Module):
    """Bi-DecoNet Encoder"""

    def __init__(self, in_channels=2, base_channels=64):
        super().__init__()

        self.conv1 = ConvBlock(
            in_channels,
            base_channels
        )

        self.conv2 = ConvBlock(
            base_channels,
            base_channels,
            stride=(2, 1)
        )

        self.dilated_densenet = DilatedDenseNet(
            in_channels=base_channels,
            growth_rate=16,
            dilation_rates=(1, 2, 4, 8)
        )

        self.out_channels = self.dilated_densenet.out_channels

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.dilated_densenet(x)
        return x


# ============================================================
# 2. GRU-Gated Feed-Forward Network
# ============================================================

class GRUGatedFFN(nn.Module):

    def __init__(self, dim, hidden_dim):
        super().__init__()

        self.norm = nn.LayerNorm(dim)

        self.fc1 = nn.Linear(dim, hidden_dim * 2)

        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )

        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x):
        residual = x

        x = self.norm(x)

        value, gate = self.fc1(x).chunk(2, dim=-1)

        x = torch.sigmoid(gate) * torch.relu(value)

        x, _ = self.gru(x)

        x = self.fc2(x)

        return residual + x


# ============================================================
# 3. Axial Transformer
# ============================================================

class TransformerBlock(nn.Module):
    """Multi-Head Self-Attention + GRU-Gated FFN"""

    def __init__(self, dim, num_heads=4):
        super().__init__()

        self.norm1 = nn.LayerNorm(dim)

        self.attention = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            batch_first=True
        )

        self.ffn = GRUGatedFFN(
            dim=dim,
            hidden_dim=dim * 2
        )

    def forward(self, x):
        residual = x

        normalized = self.norm1(x)

        attention_output, _ = self.attention(
            normalized,
            normalized,
            normalized,
            need_weights=False
        )

        x = residual + attention_output

        x = self.ffn(x)

        return x


class AxialTransformer(nn.Module):
    """
    시간축과 주파수축을 분리하여 Attention 수행.
    전체 F*T 위치에 대한 거대한 Attention 행렬을 만들지 않음.
    """

    def __init__(self, channels, num_heads=4):
        super().__init__()

        self.freq_transformer = TransformerBlock(
            channels,
            num_heads
        )

        self.time_transformer = TransformerBlock(
            channels,
            num_heads
        )

    def forward(self, x):
        batch, channels, freq, time = x.shape

        # Frequency-axis attention
        freq_x = x.permute(0, 3, 2, 1)
        freq_x = freq_x.reshape(batch * time, freq, channels)

        freq_x = self.freq_transformer(freq_x)

        freq_x = freq_x.reshape(
            batch, time, freq, channels
        )

        x = freq_x.permute(0, 3, 2, 1)

        # Time-axis attention
        time_x = x.permute(0, 2, 3, 1)
        time_x = time_x.reshape(batch * freq, time, channels)

        time_x = self.time_transformer(time_x)

        time_x = time_x.reshape(
            batch, freq, time, channels
        )

        x = time_x.permute(0, 3, 1, 2)

        return x


# ============================================================
# 4. Gated Convolution
# ============================================================

class GatedConv(nn.Module):

    def __init__(self, channels):
        super().__init__()

        self.feature_conv = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=1
        )

        self.gate_conv = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=1
        )

    def forward(self, x):
        feature = torch.tanh(self.feature_conv(x))
        gate = torch.sigmoid(self.gate_conv(x))

        return feature * gate


# ============================================================
# 5. TF-AT Block
# ============================================================

class TFATBlock(nn.Module):

    def __init__(
        self,
        in_channels=128,
        reduced_channels=64,
        num_heads=4
    ):
        super().__init__()

        self.reduce = nn.Conv2d(
            in_channels,
            reduced_channels,
            kernel_size=1
        )

        self.transformer1 = AxialTransformer(
            reduced_channels,
            num_heads
        )

        self.transformer2 = AxialTransformer(
            reduced_channels,
            num_heads
        )

        self.gated_conv = GatedConv(reduced_channels)

        self.restore = nn.Conv2d(
            reduced_channels,
            in_channels,
            kernel_size=1
        )

    def forward(self, x):
        residual = x

        x = self.reduce(x)

        x = self.transformer1(x)
        x = self.transformer2(x)

        x = self.gated_conv(x)

        x = self.restore(x)

        return residual + x

class TFATStack(nn.Module):
    """TF-AT 블록 여러 개를 연속으로 연결"""

    def __init__(
        self,
        channels=128,
        num_blocks=4,
        reduced_channels=64,
        num_heads=4
    ):
        super().__init__()

        self.blocks = nn.Sequential(
            *[
                TFATBlock(
                    in_channels=channels,
                    reduced_channels=reduced_channels,
                    num_heads=num_heads
                )
                for _ in range(num_blocks)
            ]
        )

    def forward(self, x):
        return self.blocks(x)

class MaskingDecoder(nn.Module):
    """마스크를 예측하는 Decoder"""

    def __init__(self, in_channels=128, out_channels=64):
        super().__init__()

        # 주파수 축을 2배로 복원
        self.upconv = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size=(3, 3),
            stride=(2, 1),
            padding=(1, 1),
            output_padding=(1, 0)
        )

        self.norm = nn.InstanceNorm2d(out_channels)
        self.activation = nn.LeakyReLU(0.2)

        # 마스크 출력
        self.output_conv = nn.Conv2d(
            out_channels, 1, kernel_size=1
        )
        self.output_activation = nn.Tanh()

    def forward(self, x):
        x = self.upconv(x)
        x = self.norm(x)
        x = self.activation(x)
        x = self.output_conv(x)
        x = self.output_activation(x)

        return x


class MappingDecoder(nn.Module):
    """향상된 스펙트럼을 직접 예측하는 Decoder"""

    def __init__(self, in_channels=128, out_channels=64):
        super().__init__()

        # 주파수 축을 2배로 복원
        self.upconv = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size=(3, 3),
            stride=(2, 1),
            padding=(1, 1),
            output_padding=(1, 0)
        )

        self.norm = nn.InstanceNorm2d(out_channels)
        self.activation = nn.PReLU(out_channels)

        # 스펙트럼 출력
        self.output_conv = nn.Conv2d(
            out_channels, 1, kernel_size=1
        )

    def forward(self, x):
        x = self.upconv(x)
        x = self.norm(x)
        x = self.activation(x)
        x = self.output_conv(x)

        return x

class AdaptiveFeatureFusion(nn.Module):
    """두 Decoder 출력을 주파수별 가중치로 융합"""

    def __init__(self, channels=2, hidden_channels=16):
        super().__init__()

        # Local branch
        self.local_branch = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, 2, kernel_size=1)
        )

        # Global branch
        self.global_pool = nn.AdaptiveAvgPool2d((None, 1))

        self.global_branch = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, 2, kernel_size=1)
        )

        self.softmax = nn.Softmax(dim=1)

    def forward(self, masking_output, mapping_output):
        # 두 Decoder 출력 결합
        x = torch.cat(
            [masking_output, mapping_output],
            dim=1
        )

        # Local feature
        local_weight = self.local_branch(x)

        # Global feature
        global_feature = self.global_pool(x)
        global_weight = self.global_branch(global_feature)

        # 가중치 계산
        weights = self.softmax(
            local_weight + global_weight
        )

        # 두 출력 융합
        outputs = torch.cat(
            [masking_output, mapping_output],
            dim=1
        )

        fused_output = torch.sum(
            weights * outputs,
            dim=1,
            keepdim=True
        )

        return fused_output, weights

class DenseTFATBridge(nn.Module):
    """DenseNet 출력을 128채널로 압축하여 TF-AT에 전달"""

    def __init__(
        self,
        in_channels=128,
        growth_rate=16,
        dilation_rates=(1, 2, 4, 8),
        out_channels=128
    ):
        super().__init__()

        self.dense_net = DilatedDenseNet(
            in_channels=in_channels,
            growth_rate=growth_rate,
            dilation_rates=dilation_rates
        )

        self.projection = nn.Sequential(
            nn.Conv2d(
                self.dense_net.out_channels,
                out_channels,
                kernel_size=1
            ),
            nn.InstanceNorm2d(out_channels),
            nn.PReLU(out_channels)
        )

    def forward(self, x):
        x = self.dense_net(x)
        x = self.projection(x)
        return x

class BiDecoNetEncoderPath(nn.Module):
    """Encoder → DenseNet → Projection → TF-AT Stack"""

    def __init__(self):
        super().__init__()

        self.encoder = BiDecoNetEncoder(
            in_channels=2,
            base_channels=64
        )

        self.dense_bridge = DenseTFATBridge(
            in_channels=128,
            growth_rate=16,
            dilation_rates=(1, 2, 4, 8),
            out_channels=128
        )

        self.tfat_stack = TFATStack(
            channels=128,
            num_blocks=4,
            reduced_channels=64,
            num_heads=4
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.dense_bridge(x)
        x = self.tfat_stack(x)

        return x

class BiDecoNetSpectralPath(nn.Module):
    """
    Encoder → DenseNet → TF-AT
             → Masking / Mapping Decoder
             → Adaptive Feature Fusion
    """

    def __init__(self):
        super().__init__()

        self.encoder_path = BiDecoNetEncoderPath()

        self.masking_decoder = MaskingDecoder(
            in_channels=128,
            out_channels=64
        )

        self.mapping_decoder = MappingDecoder(
            in_channels=128,
            out_channels=64
        )

        self.aff = AdaptiveFeatureFusion(
            channels=2,
            hidden_channels=16
        )

    def forward(self, x, noisy_magnitude):
        target_freq_bins = x.shape[2]

        # Encoder → DenseNet → TF-AT
        features = self.encoder_path(x)

        # Dual Decoder
        mask = self.masking_decoder(features)
        mapping_output = self.mapping_decoder(features)

        # 원본 STFT 주파수 크기 보존
        mask = mask[:, :, :target_freq_bins, :]
        mapping_output = mapping_output[:, :, :target_freq_bins, :]

        # Masking Decoder 출력에 noisy magnitude 적용
        masked_magnitude = noisy_magnitude * (1.0 + mask)

        # Mapping magnitude 음수 방지
        mapping_magnitude = mapping_output.clamp_min(0.0)

        # Adaptive Feature Fusion
        fused_magnitude, weights = self.aff(
            masked_magnitude,
            mapping_magnitude
        )

        return (
            fused_magnitude,
            mask,
            mapping_magnitude,
            weights
        )


class BiDecoNet(nn.Module):
    """
    Waveform-to-waveform Bi-DecoNet.
    Input : [B, T]
    Output: [B, T]
    """

    def __init__(self, n_fft=400, hop_length=100):
        super().__init__()

        self.n_fft = n_fft
        self.hop_length = hop_length

        self.register_buffer(
            "window",
            torch.hann_window(n_fft)
        )

        self.spectral_path = BiDecoNetSpectralPath()

    def forward(self, noisy_waveform):

        if noisy_waveform.ndim != 2:
            raise ValueError("Input must have shape [B, T]")

        window = self.window.to(noisy_waveform.device)

        noisy_stft = torch.stft(
            noisy_waveform,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=window,
            return_complex=True
        )

        noisy_magnitude = noisy_stft.abs()
        noisy_phase = torch.angle(noisy_stft)

        magnitude_feature = torch.log1p(noisy_magnitude)
        phase_feature = noisy_phase / torch.pi

        features = torch.stack(
            [magnitude_feature, phase_feature],
            dim=1
        )

        fused_magnitude, mask, mapping, weights = (
            self.spectral_path(
                features,
                noisy_magnitude.unsqueeze(1)
            )
        )

        enhanced_stft = torch.polar(
            fused_magnitude.squeeze(1),
            noisy_phase
        )

        enhanced_waveform = torch.istft(
            enhanced_stft,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=window,
            length=noisy_waveform.shape[-1]
        )

        return enhanced_waveform
