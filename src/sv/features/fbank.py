"""Log-mel filterbank features, mean-normalized per utterance."""

import torch
from torch import nn
from torchaudio.transforms import MelSpectrogram

SAMPLE_RATE = 16_000


class LogMelFbank(nn.Module):
    """Map (batch, samples) waveforms to (batch, n_mels, frames) features."""

    def __init__(self, n_mels: int = 80) -> None:
        super().__init__()
        self.mel = MelSpectrogram(
            sample_rate=SAMPLE_RATE,
            hop_length=round(SAMPLE_RATE*0.01), # 10 ms at 16 kHz
            win_length=round(SAMPLE_RATE*0.025), # 25 ms at 16 kHz
            window_fn=torch.hamming_window,
            n_fft=512,
            n_mels=n_mels,
            f_min=20,
            f_max=7600,
            power=2.0
            )

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=wav.device.type, enabled=False):
            mel = self.mel(wav.float()) # (batch, n_mels, frames)
            log_mel = torch.log(mel + 1e-6)
            return log_mel - log_mel.mean(2,keepdim=True)