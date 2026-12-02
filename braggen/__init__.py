"""bRAGgen: temporally anchored retrieval-augmented generation for MBS patient education.

Atri et al., Obesity Surgery 36:3188-3198 (2026). https://doi.org/10.1007/s11695-026-08746-7
"""
from .config import Config, load_config

__version__ = "1.0.0"
__all__ = ["Config", "load_config", "__version__"]
