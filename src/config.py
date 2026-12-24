from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    base_dir: Path = Path(__file__).resolve().parent.parent
    sample_rate: int = 16000      # ASSUMED
    clip_duration: float = 1.0    # seconds (your screenshot waveform is 1 s)
    n_mfcc: int = 40              # ASSUMED
    n_fft: int = 1024             # ASSUMED
    hop_length: int = 512         # ASSUMED
    n_mels: int = 64              # ASSUMED
    lpc_order: int = 12           # ASSUMED

    @property
    def artifacts_dir(self) -> Path:
        return self.base_dir / "artifacts"

    @property
    def dataset_dir(self) -> Path:
        return self.base_dir / "dataset"


settings = Settings()
