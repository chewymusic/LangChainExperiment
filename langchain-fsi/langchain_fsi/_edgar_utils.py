"""Shared utilities for SEC EDGAR document loaders.

Consolidates common logic used by SECEdgarLoader and
EarningsCallTranscriptLoader: constants, HTML cleaning,
rate limiting, CIK resolution, and submissions API access.
"""

from __future__ import annotations

import re
import time
from typing import Dict, List, Optional

import requests
from bs4 import BeautifulSoup

# ------------------------------------------------------------------
# Constants
# ------------------------------------------------------------------

EDGAR_BASE_URL = "https://efts.sec.gov/LATEST"
EDGAR_ARCHIVES_URL = "https://www.sec.gov/Archives/edgar/data"
EDGAR_COMPANY_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
EDGAR_SUBMISSIONS_URL = "https://data.sec.gov/submissions"
EDGAR_XBRL_URL = "https://data.sec.gov/api/xbrl"

SEC_RATE_LIMIT_DELAY = 0.12  # ~8 req/s to stay safely under SEC's 10 req/s

DEFAULT_USER_AGENT = (
    "langchain-fsi/0.1.0 (https://github.com/langchain-ai/langchain-fsi)"
)


# ------------------------------------------------------------------
# HTTP helpers
# ------------------------------------------------------------------

def build_headers(user_agent: str) -> Dict[str, str]:
    """Build HTTP headers with the required SEC User-Agent.

    Args:
        user_agent: Identifies your application and contact info.

    Returns:
        Headers dict.
    """
    return {
        "User-Agent": user_agent,
        "Accept": "application/json",
    }


def sec_rate_limit() -> None:
    """Sleep briefly to respect SEC's 10 requests/second limit."""
    time.sleep(SEC_RATE_LIMIT_DELAY)


# ------------------------------------------------------------------
# HTML cleaning
# ------------------------------------------------------------------

def clean_html(html: str) -> str:
    """Strip HTML tags and normalize whitespace.

    Removes script, style, meta, and link elements, then collapses
    excessive blank lines.

    Args:
        html: Raw HTML content.

    Returns:
        Cleaned plain text.
    """
    soup = BeautifulSoup(html, "lxml")
    for element in soup(["script", "style", "meta", "link"]):
        element.decompose()
    text = soup.get_text(separator="\n")
    lines = [line.strip() for line in text.splitlines()]
    text = "\n".join(line for line in lines if line)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ------------------------------------------------------------------
# CIK resolution
# ------------------------------------------------------------------

def normalize_cik(cik: str) -> str:
    """Normalize a CIK to a zero-padded 10-digit string.

    Args:
        cik: Raw CIK string (may have leading zeros or not).

    Returns:
        Zero-padded 10-digit CIK.
    """
    return cik.lstrip("0").zfill(10)


def resolve_cik(
    *,
    ticker: Optional[str] = None,
    cik: Optional[str] = None,
    company_name: Optional[str] = None,
    user_agent: str = DEFAULT_USER_AGENT,
    filing_type: str = "10-K",
) -> str:
    """Resolve a CIK from a ticker, raw CIK, or company name.

    Args:
        ticker: Stock ticker symbol.
        cik: Raw CIK string.
        company_name: Company name for EDGAR full-text search.
        user_agent: SEC-required User-Agent header.
        filing_type: Filing type hint for company-name search.

    Returns:
        Zero-padded 10-digit CIK string.

    Raises:
        ValueError: If no identifier is provided or lookup fails.
    """
    if cik:
        return normalize_cik(cik)

    headers = build_headers(user_agent)

    if ticker:
        sec_rate_limit()
        resp = requests.get(
            EDGAR_COMPANY_TICKERS_URL, headers=headers, timeout=30
        )
        resp.raise_for_status()
        ticker_upper = ticker.upper()
        for entry in resp.json().values():
            if entry.get("ticker", "").upper() == ticker_upper:
                return str(entry["cik_str"]).zfill(10)
        raise ValueError(f"Ticker '{ticker}' not found in SEC company tickers.")

    if company_name:
        sec_rate_limit()
        params = {"q": company_name, "dateRange": "custom", "forms": filing_type}
        resp = requests.get(
            f"{EDGAR_BASE_URL}/search-index",
            params=params,
            headers=headers,
            timeout=30,
        )
        resp.raise_for_status()
        hits = resp.json().get("hits", {}).get("hits", [])
        if not hits:
            raise ValueError(
                f"No EDGAR results found for company name '{company_name}'."
            )
        return str(hits[0]["_source"].get("entity_id", "")).zfill(10)

    raise ValueError("No valid identifier to resolve CIK.")


def validate_sec_identifier(
    ticker: Optional[str],
    cik: Optional[str],
    company_name: Optional[str],
) -> None:
    """Validate that at least one SEC identifier is provided.

    Raises:
        ValueError: If none of the identifiers are set.
    """
    if not any([ticker, cik, company_name]):
        raise ValueError(
            "At least one of 'ticker', 'cik', or 'company_name' must be provided."
        )


# ------------------------------------------------------------------
# Submissions API
# ------------------------------------------------------------------

def fetch_submissions(
    cik: str,
    user_agent: str = DEFAULT_USER_AGENT,
) -> dict:
    """Fetch company submissions data from the SEC SUBMISSIONS API.

    Args:
        cik: Zero-padded CIK.
        user_agent: SEC-required User-Agent.

    Returns:
        Parsed JSON response dict.
    """
    sec_rate_limit()
    headers = build_headers(user_agent)
    url = f"{EDGAR_SUBMISSIONS_URL}/CIK{cik}.json"
    resp = requests.get(url, headers=headers, timeout=30)
    resp.raise_for_status()
    return resp.json()


def build_filing_url(cik: str, accession: str, primary_doc: str) -> str:
    """Build the full URL to a filing's primary document.

    Args:
        cik: Zero-padded CIK.
        accession: Accession number (with dashes).
        primary_doc: Primary document filename.

    Returns:
        Full URL string.
    """
    accession_no_dash = accession.replace("-", "")
    return (
        f"{EDGAR_ARCHIVES_URL}/{cik.lstrip('0')}"
        f"/{accession_no_dash}/{primary_doc}"
    )
