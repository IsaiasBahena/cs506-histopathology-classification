import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent

if __name__ == "__main__":
    sys.exit(pytest.main([str(HERE / "tests"), "-v", *sys.argv[1:]]))