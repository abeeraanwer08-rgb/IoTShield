"""IoTShield: a lightweight intrusion detector for IoT networks (CICIoT2023)."""

from .data import DataLoader
from .detector import Detector, Prediction, ValidationError
from .evaluation import Evaluator
from .features import FeatureSelector
from .logger import Logger
from .models import MODEL_NAMES, ModelTrainer
from .preprocessing import Preprocessor
from .profiling import Profiler

__version__ = "1.0.0"

__all__ = [
    "DataLoader", "Preprocessor", "FeatureSelector", "ModelTrainer", "Evaluator",
    "Profiler", "Detector", "Prediction", "ValidationError", "Logger", "MODEL_NAMES",
]
