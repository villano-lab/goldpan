"""What the cuts share. The channels are read from `analysis.toml`, so that they are written in one place only."""
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHANNELS = tomllib.loads((ROOT / "analysis.toml").read_text(encoding="utf-8"))["rq"]["phonon_channels"]
