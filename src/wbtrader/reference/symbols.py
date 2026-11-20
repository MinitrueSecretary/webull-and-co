"""Ticker normalisation.

Sources disagree on punctuation: Wikipedia lists ``BRK.B`` where Yahoo uses
``BRK-B``. Everything is stored under the Yahoo form, and converted at the edges.
"""

from __future__ import annotations


def canonical(symbol: str) -> str:
    """Return the canonical (Yahoo-style) form of a ticker.

    Args:
        symbol: A ticker in any common style, such as ``'brk.b'`` or ``'BF/B'``.

    Returns:
        Upper-case, with class-share separators written as ``-``.
    """
    return symbol.strip().upper().replace('.', '-').replace('/', '-')


def venue_symbol(symbol: str, venue: str) -> str:
    """Return the ticker in the form a given venue expects.

    Only Yahoo's form is confirmed. Webull's class-share format has not been
    checked against the API, so it is passed through unchanged until it is.

    Args:
        symbol: Canonical ticker.
        venue: ``'yahoo'`` or ``'webull'``.

    Returns:
        The venue's spelling of the ticker.
    """
    del venue  # both venues take the canonical form until Webull's is verified
    return canonical(symbol)
