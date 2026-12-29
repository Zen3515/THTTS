"""Exercise the installed F5 audio stack during a network-free Docker build."""

import math
import struct
import tempfile
import wave
from pathlib import Path

import torch
import torchaudio
from vocos.feature_extractors import MelSpectrogramFeatures

from thtts.backends.f5_infer import prepare_reference
from thtts.english import english_ipa


def main() -> None:
    torch.set_num_threads(1)
    if "ffmpeg" not in torchaudio.list_audio_backends():
        raise RuntimeError("TorchAudio cannot load the FFmpeg shared libraries")
    if not english_ipa("hello"):
        raise RuntimeError("eSpeak cannot generate English phonemes")

    # Test the same WAV decoder, resampling, Thai IPA and Vocos feature
    # extraction used by F5 v2, without downloading model weights.
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "reference.wav")
        samples = [int(8000 * math.sin(i * math.pi / 20)) for i in range(1600)]
        with wave.open(path, "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", ""))
            wav.writeframes(struct.pack("<1600h", *samples))
        reference = prepare_reference(path, "สวัสดี", target_rms=0.1, device="cpu")
        if not reference.ipa_text or reference.audio.shape != (1, 2400):
            raise RuntimeError("F5 reference preparation failed")
        features = MelSpectrogramFeatures()(reference.audio)
        if not torch.isfinite(features).all():
            raise RuntimeError("Invalid Vocos features")
    print("THTTS image audio check passed")


if __name__ == "__main__":
    main()
