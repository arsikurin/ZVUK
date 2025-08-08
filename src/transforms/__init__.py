from src.transforms.noise_augment import NoiseAugment
from src.transforms.normalize import Normalize1D
from src.transforms.scale import RandomScale1D
from src.transforms.spec_augment import SpecAugment


class AugmentPipeline:
    def __init__(self):
        self.waveform_augs = [
            NoiseAugment(gain_db=3.0, p_gain=1.0, p_noise=0.3),
        ]
        self.feature_augs = [
            SpecAugment(n_t=2, max_t=30, n_f=2, max_f=8, p=0.9, replace_with="zero"),
            SpecAugment(n_t=2, max_t=30, n_f=2, max_f=8, p=0.9, replace_with="mean"),
        ]

    def apply_waveform(self, wav):
        for f in self.waveform_augs:
            wav = f(wav)

        return wav

    def apply_feature(self, feats):
        for f in self.feature_augs:
            feats = f(feats)

        return feats


augmenter = AugmentPipeline()
