from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ["I2I_CACHE"])
