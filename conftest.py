"""
Configuration pytest globale.
Ajoute src/ au path Python pour que les tests trouvent fraud_detection.
"""
import sys
from pathlib import Path

# Ajouter src/ au path pour que les imports fonctionnent sans installation
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
