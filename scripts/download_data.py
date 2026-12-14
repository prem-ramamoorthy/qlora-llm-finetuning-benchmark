"""Download LEDGAR into data/raw. Same as `python -m ledgar_ft.data.download`."""
import sys

from ledgar_ft.data.download import main

if __name__ == "__main__":
    sys.exit(main())
