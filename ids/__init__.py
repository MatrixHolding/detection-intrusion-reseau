import os
import sys

if sys.platform == "win32":  # msvc-runtime y pose les fichiers de Microsoft que PyTorch et XGBoost réclament ; un PC neuf ou ancien ne les a pas
    os.add_dll_directory(sys.prefix)
