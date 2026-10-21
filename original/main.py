import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    from .SystemPlatform import main
except ImportError:
    from original.SystemPlatform import main


if __name__ == '__main__':
    main()



