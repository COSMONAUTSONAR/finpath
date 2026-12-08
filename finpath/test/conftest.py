"""Makes `from src...` work when pytest is run from anywhere."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
