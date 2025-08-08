from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as F
import torchaudio.transforms as T

from src.datasets.base_dataset import BaseDataset
from src.transforms import augmenter


class ASVspoofLADataset(BaseDataset):
    def __init__(self, root: str, protocol: str, audio_dir: str, sample_rate: int = 16000, n_fft: int = 1724,
                 win_length: int = 1724, hop_length: int = 130, max_frames: int = 600,
                 n_lin_filt: int = 70, n_ceps: int = 20, fmin: int = 0.0, fmax: int = None, augment: bool = False,
                 *args,
                 **kwargs, ):
        self.root = Path(root)
        self.protocol = self.root / protocol
        self.audio_dir = self.root / audio_dir
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.win_length = win_length
        self.hop_length = hop_length
        self.max_frames = max_frames
        self.augment = augment

        self.lfcc_tx = T.LFCC(sample_rate=sample_rate, n_filter=n_lin_filt, n_lfcc=n_ceps, f_min=fmin, f_max=fmax,
                              dct_type=2, norm="ortho", log_lf=True,
                              speckwargs={"n_fft": n_fft, "win_length": win_length, "hop_length": hop_length,
                                          "center": True,
                                          "power": 2.0, "window_fn": torch.blackman_window, }, )

        index = self._create_index()
        super().__init__(index, *args, **kwargs)

    def _create_index(self) -> list[dict]:
        index = []
        with open(self.protocol) as fin:
            for line in fin:
                parts = line.strip().split()
                id_ = parts[1]
                label_str = parts[-1]
                label = 1 if label_str == "bonafide" else 0
                path = self.audio_dir / f"{id_}.flac"
                index.append({"path": path, "label": label})

        return index

    def load_object(self, path: str) -> torch.Tensor:
        audio, sr = sf.read(path)
        if sr != self.sample_rate:
            audio = librosa.resample(np.asarray(audio, dtype=np.float32), orig_sr=sr, target_sr=self.sample_rate)
        audio = torch.tensor(audio, dtype=torch.float32).unsqueeze(0)

        if self.augment:
            audio = augmenter.apply_waveform(audio)

        static = self.lfcc_tx(audio).squeeze(0)
        delta = F.compute_deltas(static)
        delta2 = F.compute_deltas(delta)
        feats = torch.cat([static, delta, delta2], dim=0)

        if self.augment:
            feats = augmenter.apply_feature(feats)

        _, T = feats.shape
        if T >= self.max_frames:
            start = (T - self.max_frames) // 2
            feats = feats[:, start:start + self.max_frames]
        else:
            pad = self.max_frames - T
            feats = torch.nn.functional.pad(feats, (0, pad), mode="constant", value=0.0)

        return feats.unsqueeze(0)
