"""Index constituents from Wikipedia.

Scraping a wiki table is fragile, so the parser checks what it expects and fails
loudly rather than returning a plausible-looking but wrong list. A failed refresh
leaves the previous snapshot in place.
"""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass
from datetime import date

import pandas as pd
import requests

from wbtrader.core.errors import DataQualityError
from wbtrader.reference.symbols import canonical

logger = logging.getLogger(__name__)

SP500_URL = 'https://en.wikipedia.org/wiki/List_of_S%26P_500_companies'
MIN_SP500_ROWS = 450
MIN_SECTORS = 10
_REQUIRED = ('Symbol', 'Security', 'GICS Sector', 'GICS Sub-Industry', 'Date added')


@dataclass(frozen=True, slots=True)
class Constituent:
    """One row of an index table.

    Attributes:
        symbol: Canonical ticker.
        name: Company name.
        sector: GICS sector.
        sub_industry: GICS sub-industry.
        date_added: Date it joined the index, or ``None`` when missing or unreadable.
    """

    symbol: str
    name: str
    sector: str
    sub_industry: str
    date_added: date | None


def parse_sp500_html(html: str, *, min_rows: int = MIN_SP500_ROWS) -> list[Constituent]:
    """Parse the S&P 500 constituents table out of the Wikipedia page.

    Args:
        html: Page source.
        min_rows: Fewest rows accepted; fewer means the page changed shape.

    Returns:
        The constituents, in table order.

    Raises:
        DataQualityError: If the table is missing, lacks an expected column, is
            too short, or has too few distinct sectors.
    """
    try:
        tables = pd.read_html(io.StringIO(html), flavor='lxml')
    except ValueError as exc:
        raise DataQualityError(f'No tables found in the S&P 500 page: {exc}') from exc

    table = next((t for t in tables if all(c in t.columns for c in _REQUIRED)), None)
    if table is None:
        raise DataQualityError(
            f'S&P 500 table not found: no table has all of {", ".join(_REQUIRED)}'
        )
    if len(table) < min_rows:
        raise DataQualityError(f'S&P 500 table has only {len(table)} rows (expected {min_rows}+)')
    sectors = {str(s) for s in table['GICS Sector'].dropna()}
    if len(sectors) < MIN_SECTORS:
        raise DataQualityError(f'S&P 500 table lists only {len(sectors)} sectors')

    dates = pd.to_datetime(table['Date added'], errors='coerce')
    rows: list[Constituent] = []
    for index, record in enumerate(table.to_dict('records')):
        symbol = canonical(str(record['Symbol']))
        added = dates.iloc[index]
        rows.append(
            Constituent(
                symbol=symbol,
                name=str(record['Security']),
                sector=str(record['GICS Sector']),
                sub_industry=str(record['GICS Sub-Industry']),
                date_added=None if pd.isna(added) else added.date(),
            )
        )
    duplicates = len(rows) - len({row.symbol for row in rows})
    if duplicates:
        raise DataQualityError(f'S&P 500 table lists {duplicates} symbols twice')
    return rows


def fetch_sp500(*, timeout: float = 20.0) -> list[Constituent]:
    """Download and parse the current S&P 500 constituents.

    Args:
        timeout: Request timeout in seconds.

    Returns:
        The constituents.

    Raises:
        DataQualityError: If the page cannot be fetched or parsed.
    """
    try:
        response = requests.get(
            SP500_URL, timeout=timeout, headers={'User-Agent': 'research-client'}
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        raise DataQualityError(f'Could not fetch the S&P 500 page: {exc}') from exc
    constituents = parse_sp500_html(response.text)
    logger.info('Fetched %d S&P 500 constituents', len(constituents))
    return constituents
