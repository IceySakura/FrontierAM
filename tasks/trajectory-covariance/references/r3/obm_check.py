"""Compatibility entry for the original r3 tuning command, also under python -I."""
import runpy
from pathlib import Path

if __name__ == '__main__':
    runpy.run_path(str(Path(__file__).parent / 'obm/fit.py'), run_name='__main__')
