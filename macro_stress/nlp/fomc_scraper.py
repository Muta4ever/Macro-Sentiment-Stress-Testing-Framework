"""FOMC statement scraper.

Fetches Federal Open Market Committee (FOMC) monetary policy statement text
from the Federal Reserve Board's website. Each year's releases are indexed at
``{year}-press-fomc.htm`` and individual statements follow the stable URL
pattern ``monetaryYYYYMMDDa.htm``.

The scraper:
  1. lists statement links for a given set of years,
  2. downloads and parses each statement page, extracting the body text,
  3. returns a tidy DataFrame (date, url, text) ready for sentiment scoring.
"""

from __future__ import annotations

import logging
import re
from datetime import date

import pandas as pd
import requests
from bs4 import BeautifulSoup

from ..config import FOMC_BASE, FOMC_USER_AGENT, FOMC_YEAR_INDEX

logger = logging.getLogger(__name__)

# Regex for the statement URL tail: monetaryYYYYMMDDa.htm
_STATEMENT_RE = re.compile(r"monetary(\d{8})a\.htm")


def _session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": FOMC_USER_AGENT})
    return s


def fetch_statement_links(years: range | list[int]) -> list[tuple[date, str]]:
    """Return ``[(statement_date, absolute_url), ...]`` for the given years.

    Filters the yearly index down to actual monetary-policy statement releases
    (``monetary...a.htm``) and skips other releases that share dates
    (e.g. projections, longer-run-goals statements). Deduplicates by URL.
    """
    session = _session()
    out: list[tuple[date, str]] = []
    seen: set[str] = set()

    for year in years:
        index_url = FOMC_YEAR_INDEX.format(year=year)
        try:
            resp = session.get(index_url, timeout=30)
            resp.raise_for_status()
        except requests.RequestException as exc:
            logger.warning("Could not fetch FOMC index for %s: %s", year, exc)
            continue

        soup = BeautifulSoup(resp.text, "html.parser")
        for a in soup.find_all("a", href=_STATEMENT_RE):
            href = a["href"]
            match = _STATEMENT_RE.search(href)
            if not match:
                continue
            yyyymmdd = match.group(1)
            stmt_date = pd.to_datetime(yyyymmdd, format="%Y%m%d").date()
            absolute = href if href.startswith("http") else FOMC_BASE + href
            if absolute in seen:
                continue
            seen.add(absolute)
            out.append((stmt_date, absolute))

    out.sort(key=lambda x: x[0])
    logger.info("Found %d FOMC statement links across %d years.", len(out), len(years))
    return out


def fetch_statement_text(url: str, session: requests.Session | None = None) -> str:
    """Download one statement page and return its body text.

    The Fed wraps each statement's prose in a ``<div class="col-md-8 col-sm-8">``
    content region. We grab that block, drop nav elements, and normalize
    whitespace. Returns the cleaned text.
    """
    session = session or _session()
    resp = session.get(url, timeout=30)
    resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "html.parser")
    # The statement body lives in the main content column. Several selectors
    # have been used over the years; try the most specific first, then fallbacks.
    # NOTE: div.col-md-8.col-sm-8 holds only the header metadata on recent pages;
    # div#article contains the full statement body. Order matters.
    article = (
        soup.select_one("div#article")
        or soup.select_one("main")
        or soup.select_one("div.col-md-8.col-sm-8")
        or soup.body
    )
    if article is None:
        logger.warning("No content container found at %s", url)
        return ""

    # Remove navigation/share boilerplate before extracting text.
    for tag in article.select(".articleFooter, .share, .date, nav, .breadcrumbs"):
        tag.decompose()

    text = article.get_text("\n", strip=True)

    # Strip the page-header boilerplate that precedes the actual statement prose
    # (e.g. "January 31, 2024 / Federal Reserve issues FOMC statement / For
    # release at 2:00 p.m. EST / Share / PDF ..."). Cut everything up to the
    # first sentence-opening word typical of FOMC statements.
    boilerplate_markers = [
        "Recent indicators suggest",
        "In light of",
        "The Federal Open Market Committee",
        "The Committee seeks",
        "Information received",
    ]
    cut = -1
    for marker in boilerplate_markers:
        idx = text.find(marker)
        if idx != -1:
            cut = idx
            break
    if cut != -1:
        text = text[cut:]

    # Collapse runs of blank lines left behind by removed elements.
    text = re.sub(r"\n{2,}", "\n", text).strip()
    return text


def build_fomc_corpus(
    years: range | list[int] | None = None,
) -> pd.DataFrame:
    """Return a DataFrame of ``[date, url, text]`` for every statement.

    Parameters
    ----------
    years:
        Years to scrape. Defaults to 2015 -> current year (covers the full
        hiking cycle, ZIRP, and the recent tightening regime).
    """
    if years is None:
        years = range(2015, date.today().year + 1)

    links = fetch_statement_links(years)
    session = _session()

    rows: list[dict] = []
    for stmt_date, url in links:
        try:
            text = fetch_statement_text(url, session=session)
        except requests.RequestException as exc:
            logger.warning("Failed to fetch statement %s (%s): %s", stmt_date, url, exc)
            continue
        if not text:
            logger.warning("Empty statement text at %s (%s)", stmt_date, url)
            continue
        rows.append({"date": stmt_date, "url": url, "text": text})
        logger.info("Scraped statement %s (%d chars)", stmt_date, len(text))

    if not rows:
        raise RuntimeError("No FOMC statements could be scraped — check connectivity.")

    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    logger.info("Corpus built: %d statements.", len(df))
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    corpus = build_fomc_corpus(years=range(2024, date.today().year + 1))
    print(corpus[["date", "text"]].head())
    print(f"\nCorpus shape: {corpus.shape}")
