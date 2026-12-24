import librosa
import numpy as np


def load_audio_fixed_length(path, sample_rate: int, duration: float) -> np.ndarray:
    """Load mono audio, normalise the peak, and pad/crop to a fixed length."""
    signal, _ = librosa.load(path, sr=sample_rate, mono=True)
    target = int(sample_rate * duration)
    if len(signal) > target:
        # keep the loudest window instead of blindly taking the start
        energy = np.convolve(signal ** 2, np.ones(target), mode="valid") if len(signal) < 10 * target else None
        start = int(np.argmax(energy)) if energy is not None else (len(signal) - target) // 2
        signal = signal[start:start + target]
    signal = np.pad(signal, (0, target - len(signal)))
    peak = np.max(np.abs(signal))
    if peak > 0:
        signal = signal / peak
    return signal.astype(np.float32)
