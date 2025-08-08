import math
import random

import numpy as np
import torch
import torchaudio.functional as F


class NoiseAugment:
    def __init__(self, gain_db, p_gain, p_noise):
        self.gain_db, self.p_gain, self.p_noise = gain_db, p_gain, p_noise

    def __call__(self, wav: torch.Tensor):
        if np.random.rand() < self.p_gain:
            gain = random.uniform(-self.gain_db, self.gain_db)
            wav = wav * math.pow(10, gain / 20)

        if np.random.rand() < self.p_noise:
            noise = torch.randn_like(wav)
            wav = F.add_noise(wav, noise, torch.empty(wav.size(0), device=wav.device).uniform_(15, 25))

        return wav
