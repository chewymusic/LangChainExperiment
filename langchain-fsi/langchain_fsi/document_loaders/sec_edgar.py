"""SEC EDGAR document loader for LangChain.

Loads SEC EDGAR filings (10-K, 10-Q, 8-K, proxy statements) by company name,
CIK, or ticker symbol. Supports XBRL parsing for structured financial data
extraction.

Example:
    .. code-block:: python

        from langchain_fsi import SECEdgarLoader

        # Load by ticker
        loader = SECEdgarLoader(
            ticker="AAPL",
            filing_type="10-K",
            num_filings=3,
            user_agent="MyApp contact@example.com",
        )
        docs = loader.load()

        # Load by CIK
        loader = SECEdgarLoader(
            cik="0000320193",
            filing_type="10-Q",
            num_filings=1,
            user_agent="MyApp contact@example.com",
        )
        docs = loader.load()
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, AsyncIterator, Dict, Iterator, List, Optional

import aiohttp
import requests
from bs4 import BeautifulSoup
from langchain_core.documents import Document
from langchain_core.document_loaders import BaseLoader
from pydantic import BaseModel, Field

from langchain_fsi._edgar_utils import (
    EDGAR_ARCHIVES_URL,
    EDGAR_XBRL_URL,
    SEC_RATE_LIMIT_DELAY,
    build_filing_url,
    build_headers,
    clean_html,
    fetch_submissions,
    resolve_cik,
    sec_rate_limit,
    validate_sec_identifier,
)

logger = logging.getLogger(__name__)

VALID_FILING_TYPES = frozenset({
    "10-K", "10-Q", "8-K", "DEF 14A", "S-1", "S-3",
    "20-F", "6-K", "13F-HR", "SC 13D", "SC 13G",
    "4", "3", "5", "FWP", "424B2", "424B4",
})


class FilingMetadata(BaseModel):
    """Metadata for a single SEC filing."""

    accession_number: str = Field(description="SEC accession number for the filing.")
    filing_type: str = Field(description="Type of filing (e.g. 10-K, 10-Q, 8-K).")
    filing_date: str = Field(description="Date the filing was submitted (YYYY-MM-DD).")
    company_name: str = Field(default="", description="Registrant company name.")
    cik: str = Field(description="Central Index Key for the filer.")
    period_of_report: str = Field(
        default="", description="Period of report date (YYYY-MM-DD)."
    )
    primary_document: str = Field(
        default="", description="Filename of the primary document."
    )
    primary_document_url: str = Field(
        default="", description="Full URL to the primary document."
    )
    filing_index_url: str = Field(
        default="", description="URL to the filing index page."
    )
    ticker: str = Field(default="", description="Ticker symbol, if resolved.")


class XBRLFact(BaseModel):
    """A single XBRL fact extracted from a filing."""

    concept: str = Field(description="XBRL taxonomy concept name.")
    value: str = Field(description="Reported value.")
    unit: str = Field(default="", description="Unit of measurement (e.g. USD, shares).")
    period_start: str = Field(default="", description="Start of reporting period.")
    period_end: str = Field(default="", description="End of reporting period.")
    period_instant: str = Field(default="", description="Instant date if point-in-time.")


class SECEdgarLoader(BaseLoader):
    """Load SEC EDGAR filings as LangChain Document objects.

    Retrieves filings from the SEC EDGAR full-text search system and
    SUBMISSIONS API. Supports lookup by ticker symbol, CIK number, or
    company name. Optionally parses XBRL data for structured financial
    extraction.

    Args:
        ticker: Stock ticker symbol (e.g. "AAPL").
        cik: SEC Central Index Key (e.g. "0000320193").
        company_name: Company name for full-text search.
        filing_type: SEC filing type to retrieve (e.g. "10-K", "10-Q").
        num_filings: Maximum number of filings to load.
        user_agent: Required by SEC — identify your application and contact.
        include_exhibits: Whether to load filing exhibits/attachments.
        parse_xbrl: Whether to attempt XBRL parsing for structured data.
        start_date: Filter filings on or after this date (YYYY-MM-DD).
        end_date: Filter filings on or before this date (YYYY-MM-DD).

    Raises:
        ValueError: If none of ticker, cik, or company_name is provided.

    Example:
        .. code-block:: python

            loader = SECEdgarLoader(
                ticker="MSFT",
                filing_type="10-K",
                num_filings=2,
                user_agent="MyApp admin@example.com",
            )
            documents = loader.load()
            print(documents[0].metadata["filing_date"])
    """

    def __init__(
        self,
        *,
        ticker: Optional[str] = None,
        cik: Optional[str] = None,
        company_name: Optional[str] = None,
        filing_type: str = "10-K",
        num_filings: int = 5,
        user_agent: str = "langchain-fsi/0.1.0 (https://github.com/langchain-ai/langchain-fsi)",
        include_exhibits: bool = False,
        parse_xbrl: bool = False,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> None:
        validate_sec_identifier(ticker, cik, company_name)
        self.ticker = ticker
        self.cik = cik
        self.company_name = company_name
        self.filing_type = filing_type
        self.num_filings = num_filings
        self.user_agent = user_agent
        self.include_exhibits = include_exhibits
        self.parse_xbrl = parse_xbrl
        self.start_date = start_date
        self.end_date = end_date

    def _headers(self) -> Dict[str, str]:
        """Build HTTP headers with required User-Agent."""
        return build_headers(self.user_agent)

    def _resolve_cik(self) -> str:
        """Resolve the CIK number from ticker or company name.

        Returns:
            A zero-padded 10-digit CIK string.

        Raises:
            ValueError: If the identifier cannot be resolved.
        """
        return resolve_cik(
            ticker=self.ticker,
            cik=self.cik,
            company_name=self.company_name,
            user_agent=self.user_agent,
            filing_type=self.filing_type,
        )

    # ------------------------------------------------------------------
    # Filing index retrieval
    # ------------------------------------------------------------------

    def _get_filing_metadata_list(self, cik: str) -> List[FilingMetadata]:
        """Fetch filing metadata from the SUBMISSIONS API.

        Args:
            cik: Zero-padded CIK.

        Returns:
            A list of :class:`FilingMetadata` objects.
        """
        data = fetch_submissions(cik, self.user_agent)

        company_name = data.get("name", "")
        tickers = data.get("tickers", [])
        ticker_str = tickers[0] if tickers else (self.ticker or "")

        recent = data.get("filings", {}).get("recent", {})
        forms = recent.get("form", [])
        dates = recent.get("filingDate", [])
        accessions = recent.get("accessionNumber", [])
        primary_docs = recent.get("primaryDocument", [])
        periods = recent.get("reportDate", [])

        results: List[FilingMetadata] = []
        for i, form in enumerate(forms):
            if form != self.filing_type:
                continue

            filing_date = dates[i] if i < len(dates) else ""

            # Apply date filters
            if self.start_date and filing_date < self.start_date:
                continue
            if self.end_date and filing_date > self.end_date:
                continue

            accession = accessions[i] if i < len(accessions) else ""
            accession_no_dash = accession.replace("-", "")
            primary_doc = primary_docs[i] if i < len(primary_docs) else ""
            period = periods[i] if i < len(periods) else ""

            doc_url = build_filing_url(cik, accession, primary_doc)
            index_url = (
                f"{EDGAR_ARCHIVES_URL}/{cik.lstrip('0')}"
                f"/{accession_no_dash}/{accession}-index.htm"
            )

            results.append(
                FilingMetadata(
                    accession_number=accession,
                    filing_type=form,
                    filing_date=filing_date,
                    company_name=company_name,
                    cik=cik,
                    period_of_report=period,
                    primary_document=primary_doc,
                    primary_document_url=doc_url,
                    filing_index_url=index_url,
                    ticker=ticker_str,
                )
            )

            if len(results) >= self.num_filings:
                break

        return results

    # ------------------------------------------------------------------
    # Document content retrieval
    # ------------------------------------------------------------------

    def _fetch_filing_content(self, meta: FilingMetadata) -> str:
        """Download and clean the primary filing document.

        Handles HTML filings by stripping tags and normalizing whitespace.

        Args:
            meta: Filing metadata with URL info.

        Returns:
            Cleaned text content of the filing.
        """
        sec_rate_limit()
        headers = {**self._headers(), "Accept": "text/html,application/xhtml+xml,*/*"}
        resp = requests.get(meta.primary_document_url, headers=headers, timeout=60)
        resp.raise_for_status()

        content_type = resp.headers.get("Content-Type", "")
        raw = resp.text

        if "html" in content_type or raw.strip().startswith("<"):
            return clean_html(raw)

        return raw

    # ------------------------------------------------------------------
    # XBRL parsing
    # ------------------------------------------------------------------

    def _fetch_xbrl_facts(self, cik: str) -> List[XBRLFact]:
        """Fetch company XBRL facts from the SEC XBRL API.

        Uses the companyfacts endpoint to retrieve structured financial data.

        Args:
            cik: Zero-padded CIK.

        Returns:
            List of :class:`XBRLFact` objects.
        """
        sec_rate_limit()
        url = f"{EDGAR_XBRL_URL}/companyfacts/CIK{cik}.json"
        resp = requests.get(url, headers=self._headers(), timeout=30)
        resp.raise_for_status()
        data = resp.json()

        facts: List[XBRLFact] = []
        for taxonomy, concepts in data.get("facts", {}).items():
            for concept_name, concept_data in concepts.items():
                units = concept_data.get("units", {})
                for unit_label, entries in units.items():
                    for entry in entries[-10:]:  # Last 10 entries per concept
                        facts.append(
                            XBRLFact(
                                concept=f"{taxonomy}:{concept_name}",
                                value=str(entry.get("val", "")),
                                unit=unit_label,
                                period_start=entry.get("start", ""),
                                period_end=entry.get("end", ""),
                                period_instant=entry.get("end", "")
                                if "start" not in entry
                                else "",
                            )
                        )
        return facts

    def _format_xbrl_section(self, facts: List[XBRLFact]) -> str:
        """Format XBRL facts into a readable text section.

        Args:
            facts: List of XBRL facts.

        Returns:
            Formatted text section.
        """
        if not facts:
            return ""

        lines = ["\n\n--- XBRL STRUCTURED DATA ---\n"]
        for fact in facts:
            period = fact.period_instant or f"{fact.period_start} to {fact.period_end}"
            lines.append(
                f"  {fact.concept}: {fact.value} {fact.unit} ({period})"
            )
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Exhibit handling
    # ------------------------------------------------------------------

    def _fetch_exhibits(self, meta: FilingMetadata) -> List[Document]:
        """Fetch exhibits attached to a filing.

        Args:
            meta: Filing metadata.

        Returns:
            List of Document objects, one per exhibit.
        """
        sec_rate_limit()
        index_url = meta.filing_index_url
        resp = requests.get(index_url, headers=self._headers(), timeout=30)
        if resp.status_code != 200:
            logger.warning("Could not fetch filing index: %s", index_url)
            return []

        soup = BeautifulSoup(resp.text, "lxml")
        exhibit_docs: List[Document] = []

        for row in soup.select("table.tableFile tr"):
            cells = row.find_all("td")
            if len(cells) < 4:
                continue

            doc_type = cells[3].get_text(strip=True) if len(cells) > 3 else ""
            link = cells[2].find("a") if len(cells) > 2 else None

            if not link or not doc_type.upper().startswith("EX"):
                continue

            href = link.get("href", "")
            if not href.startswith("http"):
                href = f"https://www.sec.gov{href}"

            exhibit_name = cells[2].get_text(strip=True)

            sec_rate_limit()
            try:
                ex_resp = requests.get(href, headers=self._headers(), timeout=60)
                ex_resp.raise_for_status()
                content = clean_html(ex_resp.text) if "html" in ex_resp.headers.get(
                    "Content-Type", ""
                ) else ex_resp.text
            except requests.RequestException as e:
                logger.warning("Failed to fetch exhibit %s: %s", href, e)
                continue

            exhibit_docs.append(
                Document(
                    page_content=content,
                    metadata={
                        **meta.model_dump(),
                        "document_type": "exhibit",
                        "exhibit_type": doc_type,
                        "exhibit_name": exhibit_name,
                        "exhibit_url": href,
                        "source": href,
                    },
                )
            )

        return exhibit_docs

    # ------------------------------------------------------------------
    # Core loader interface
    # ------------------------------------------------------------------

    def lazy_load(self) -> Iterator[Document]:
        """Lazily load SEC filings as LangChain Document objects.

        Yields:
            Document objects with filing content and rich metadata.
        """
        cik = self._resolve_cik()
        filings = self._get_filing_metadata_list(cik)

        if not filings:
            logger.warning(
                "No %s filings found for CIK %s", self.filing_type, cik
            )
            return

        xbrl_facts: List[XBRLFact] = []
        if self.parse_xbrl:
            try:
                xbrl_facts = self._fetch_xbrl_facts(cik)
            except Exception as e:
                logger.warning("XBRL fetch failed for CIK %s: %s", cik, e)

        xbrl_section = self._format_xbrl_section(xbrl_facts) if xbrl_facts else ""

        for meta in filings:
            try:
                content = self._fetch_filing_content(meta)
            except requests.RequestException as e:
                logger.error(
                    "Failed to fetch filing %s: %s", meta.accession_number, e
                )
                continue

            if xbrl_section:
                content = content + xbrl_section

            metadata = {
                **meta.model_dump(),
                "source": meta.primary_document_url,
                "document_type": "filing",
            }
            if xbrl_facts:
                metadata["xbrl_fact_count"] = len(xbrl_facts)

            yield Document(page_content=content, metadata=metadata)

            if self.include_exhibits:
                try:
                    exhibits = self._fetch_exhibits(meta)
                    yield from exhibits
                except Exception as e:
                    logger.warning(
                        "Failed to fetch exhibits for %s: %s",
                        meta.accession_number,
                        e,
                    )

    async def alazy_load(self) -> AsyncIterator[Document]:
        """Async lazy load SEC filings.

        This implementation uses asyncio to concurrently fetch filing content.

        Yields:
            Document objects with filing content and rich metadata.
        """
        cik = self._resolve_cik()
        filings = self._get_filing_metadata_list(cik)

        if not filings:
            logger.warning(
                "No %s filings found for CIK %s", self.filing_type, cik
            )
            return

        xbrl_section = ""
        if self.parse_xbrl:
            try:
                xbrl_facts = self._fetch_xbrl_facts(cik)
                xbrl_section = self._format_xbrl_section(xbrl_facts)
            except Exception as e:
                logger.warning("XBRL fetch failed: %s", e)

        async with aiohttp.ClientSession(
            headers=self._headers()
        ) as session:
            for meta in filings:
                try:
                    await asyncio.sleep(SEC_RATE_LIMIT_DELAY)
                    async with session.get(
                        meta.primary_document_url, timeout=aiohttp.ClientTimeout(total=60)
                    ) as resp:
                        resp.raise_for_status()
                        raw = await resp.text()
                        content_type = resp.headers.get("Content-Type", "")

                    if "html" in content_type or raw.strip().startswith("<"):
                        content = clean_html(raw)
                    else:
                        content = raw

                    if xbrl_section:
                        content = content + xbrl_section

                    metadata = {
                        **meta.model_dump(),
                        "source": meta.primary_document_url,
                        "document_type": "filing",
                    }

                    yield Document(page_content=content, metadata=metadata)

                except Exception as e:
                    logger.error(
                        "Async fetch failed for %s: %s", meta.accession_number, e
                    )
