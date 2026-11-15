"""Entry point for ``uv run python main.py``.

The real interface is :mod:`wbtrader.cli`; this file only forwards to it so the
program can be started without installing the console script.
"""

from wbtrader.cli import main

if __name__ == '__main__':
    main()
