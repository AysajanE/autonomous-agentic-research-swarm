"""Offline candidate control, also usable as the fixture brief's Done command."""
from pathlib import Path
import sys
if '--dirty' in sys.argv:
    Path('untracked').write_text('dirty\n')
