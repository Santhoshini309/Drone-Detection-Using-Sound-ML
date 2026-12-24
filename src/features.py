import librosa
import numpy as np


def extract_mfcc(signal, sr, n_mfcc, n_fft, hop_length):
    mfcc = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop_length)
    return np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)]).astype(np.float32)


def extract_lpcc(signal, sr, order, n_fft, hop_length):
    """Linear Predictive Cepstral Coefficients, summarised over all frames."""
    frames = librosa.util.frame(signal, frame_length=n_fft, hop_length=hop_length).T
    rows = []
    for frame in frames:
        if np.max(np.abs(frame)) < 1e-4:
            continue
        a = librosa.lpc((frame * np.hamming(len(frame))).astype(np.float64), order=order)
        c = np.zeros(order)
        for n in range(1, order + 1):
            c[n - 1] = -a[n] - sum((k / n) * c[k - 1] * a[n - k] for k in range(1, n))
        rows.append(c)
    rows = np.nan_to_num(np.array(rows)) if rows else np.zeros((1, order))
    return np.concatenate([rows.mean(axis=0), rows.std(axis=0)]).astype(np.float32)


def extract_log_mel_spectrogram(signal, sr, n_fft, hop_length, n_mels):
    mel = librosa.feature.melspectrogram(y=signal, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels)
    log_mel = librosa.power_to_db(mel, ref=np.max)
    return ((log_mel + 80.0) / 80.0).astype(np.float32)  # scale to 0..1
