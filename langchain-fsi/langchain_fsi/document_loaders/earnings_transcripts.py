"""Earnings call transcript loader for LangChain.

Loads earnings call transcripts from SEC EDGAR 8-K/FWP filings and parses
them into structured segments (prepared remarks, Q&A) with speaker
identification.

Example:
    .. code-block:: python

        from langchain_fsi import EarningsCallTranscriptLoader

        loader = EarningsCallTranscriptLoader(
            ticker="AAPL",
            num_transcripts=2,
            user_agent="MyApp contact@example.com",
        )
        docs = loader.load()
        # Each doc has metadata: company, quarter, date, speakers, segment_type
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from typing import Any, Dict, Iterator, List, Optional

import aiohttp
import requests
from bs4 import BeautifulSoup
from langchain_core.documents import Document
from langchain_core.document_loaders import BaseLoader
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

EDGAR_SUBMISSIONS_URL = "https://data.sec.gov/submissions"
EDGAR_ARCHIVES_URL = "https://www.sec.gov/Archives/edgar/data"
EDGAR_COMPANY_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_RATE_LIMIT_DELAY = 0.12

# Patterns for identifying transcript structure
SPEAKER_PATTERN = re.compile(
    r"^([A-Z][A-Za-z\s\.\-']+?)(?:\s*[-–—]\s*|\s*,\s*)"
    r"((?:Chief|President|CEO|CFO|COO|CTO|SVP|VP|EVP|Director|Analyst|Managing"
    r"|Senior|Head|Partner|Executive|General|Treasurer|Secretary|Controller"
    r"|Officer|Chairman|Chairwoman)[\w\s,&]*?)$",
    re.MULTILINE,
)
QA_SECTION_MARKERS = [
    "question-and-answer session",
    "question and answer session",
    "questions and answers",
    "q&a session",
    "q & a session",
    "q&a",
    "operator:",
    "we will now begin the question-and-answer",
    "we'll now begin the question-and-answer",
    "open the line for questions",
]
PREPARED_REMARKS_MARKERS = [
    "prepared remarks",
    "opening remarks",
    "presentation",
    "management discussion",
]


class TranscriptSegment(BaseModel):
    """A segment of an earnings call transcript."""

    speaker: str = Field(default="", description="Name of the speaker.")
    title: str = Field(default="", description="Title/role of the speaker.")
    segment_type: str = Field(
        default="prepared_remarks",
        description="Type of segment: 'prepared_remarks', 'qa_question', 'qa_answer', or 'operator'.",
    )
    content: str = Field(description="Text content of the segment.")


class EarningsCallTranscriptLoader(BaseLoader):
    """Load earnings call transcripts from SEC EDGAR filings.

    Searches for 8-K or FWP filings that contain earnings call transcripts,
    then parses them into structured segments with speaker identification.

    Args:
        ticker: Stock ticker symbol.
        cik: SEC Central Index Key.
        company_name: Company name for search.
        num_transcripts: Maximum number of transcripts to load.
        user_agent: Required User-Agent for SEC requests.
        segment_transcripts: If True, return one Document per speaker segment.
            If False, return one Document per transcript.
        filing_types: Filing types to search for transcripts.

    Raises:
        ValueError: If none of ticker, cik, or company_name is provided.

    Example:
        .. code-block:: python

            loader = EarningsCallTranscriptLoader(
                ticker="MSFT",
                num_transcripts=1,
                user_agent="MyApp admin@example.com",
            )
            docs = loader.load()
            for doc in docs:
                print(f"{doc.metadata['speaker']}: {doc.page_content[:100]}")
    """

    def __init__(
        self,
        *,
        ticker: Optional[str] = None,
        cik: Optional[str] = None,
        company_name: Optional[str] = None,
        num_transcripts: int = 3,
        user_agent: str = "langchain-fsi/0.1.0 (https://github.com/langchain-ai/langchain-fsi)",
        segment_transcripts: bool = True,
        filing_types: Optional[List[str]] = None,
    ) -> None:
        if not any([ticker, cik, company_name]):
            raise ValueError(
                "At least one of 'ticker', 'cik', or 'company_name' must be provided."
            )
        self.ticker = ticker
        self.cik = cik
        self.company_name = company_name
        self.num_transcripts = num_transcripts
        self.user_agent = user_agent
        self.segment_transcripts = segment_transcripts
        self.filing_types = filing_types or ["8-K", "FWP"]

    def _headers(self) -> Dict[str, str]:
        return {"User-Agent": self.user_agent, "Accept": "application/json"}

    def _rate_limit(self) -> None:
        time.sleep(SEC_RATE_LIMIT_DELAY)

    def _resolve_cik(self) -> str:
        """Resolve CIK from ticker or company name."""
        if self.cik:
            return self.cik.lstrip("0").zfill(10)

        if self.ticker:
            self._rate_limit()
            resp = requests.get(
                EDGAR_COMPANY_TICKERS_URL, headers=self._headers(), timeout=30
            )
            resp.raise_for_status()
            ticker_upper = self.ticker.upper()
            for entry in resp.json().values():
                if entry.get("ticker", "").upper() == ticker_upper:
                    return str(entry["cik_str"]).zfill(10)
            raise ValueError(f"Ticker '{self.ticker}' not found.")

        raise ValueError("Cannot resolve CIK without ticker or CIK.")

    def _get_transcript_filings(self, cik: str) -> List[Dict[str, str]]:
        """Find filings likely containing earnings call transcripts.

        Args:
            cik: Zero-padded CIK.

        Returns:
            List of dicts with filing info (accession, url, date, etc.).
        """
        self._rate_limit()
        url = f"{EDGAR_SUBMISSIONS_URL}/CIK{cik}.json"
        resp = requests.get(url, headers=self._headers(), timeout=30)
        resp.raise_for_status()
        data = resp.json()

        company_name = data.get("name", "")
        recent = data.get("filings", {}).get("recent", {})
        forms = recent.get("form", [])
        dates = recent.get("filingDate", [])
        accessions = recent.get("accessionNumber", [])
        primary_docs = recent.get("primaryDocument", [])
        descriptions = recent.get("primaryDocDescription", [])

        results: List[Dict[str, str]] = []
        for i, form in enumerate(forms):
            if form not in self.filing_types:
                continue

            desc = (descriptions[i] if i < len(descriptions) else "").lower()
            is_transcript = any(
                term in desc
                for term in [
                    "earning", "transcript", "call", "quarter",
                    "results", "conference",
                ]
            )
            if not is_transcript and form == "8-K":
                is_transcript = True

            if not is_transcript:
                continue

            accession = accessions[i] if i < len(accessions) else ""
            accession_no_dash = accession.replace("-", "")
            primary_doc = primary_docs[i] if i < len(primary_docs) else ""

            results.append({
                "accession": accession,
                "date": dates[i] if i < len(dates) else "",
                "form": form,
                "company_name": company_name,
                "url": (
                    f"{EDGAR_ARCHIVES_URL}/{cik.lstrip('0')}"
                    f"/{accession_no_dash}/{primary_doc}"
                ),
            })

            if len(results) >= self.num_transcripts:
                break

        return results

    def _fetch_and_clean(self, url: str) -> str:
        """Fetch a filing document and clean HTML."""
        self._rate_limit()
        resp = requests.get(url, headers={**self._headers(), "Accept": "*/*"}, timeout=60)
        resp.raise_for_status()

        raw = resp.text
        if raw.strip().startswith("<"):
            soup = BeautifulSoup(raw, "lxml")
            for el in soup(["script", "style", "meta", "link"]):
                el.decompose()
            text = soup.get_text(separator="\n")
            lines = [line.strip() for line in text.splitlines()]
            text = "\n".join(line for line in lines if line)
            return re.sub(r"\n{3,}", "\n\n", text).strip()
        return raw

    def _detect_qa_start(self, text: str) -> int:
        """Find the character index where the Q&A section begins.

        Args:
            text: Full transcript text.

        Returns:
            Character index of Q&A start, or -1 if not found.
        """
        text_lower = text.lower()
        for marker in QA_SECTION_MARKERS:
            idx = text_lower.find(marker)
            if idx != -1:
                return idx
        return -1

    def _parse_speakers(self, text: str) -> List[TranscriptSegment]:
        """Parse transcript text into speaker segments.

        Args:
            text: Full transcript text.

        Returns:
            List of TranscriptSegment objects.
        """
        qa_start = self._detect_qa_start(text)

        segments: List[TranscriptSegment] = []
        matches = list(SPEAKER_PATTERN.finditer(text))

        if not matches:
            return [
                TranscriptSegment(
                    speaker="Unknown",
                    title="",
                    segment_type="prepared_remarks",
                    content=text.strip(),
                )
            ]

        for i, match in enumerate(matches):
            speaker = match.group(1).strip()
            title = match.group(2).strip()
            start = match.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            content = text[start:end].strip()

            if qa_start != -1 and match.start() >= qa_start:
                if "analyst" in title.lower() or "managing director" in title.lower():
                    seg_type = "qa_question"
                else:
                    seg_type = "qa_answer"
            else:
                seg_type = "prepared_remarks"

            segments.append(
                TranscriptSegment(
                    speaker=speaker,
                    title=title,
                    segment_type=seg_type,
                    content=content,
                )
            )

        return segments

    def _extract_quarter_info(self, text: str, filing_date: str) -> Dict[str, str]:
        """Extract fiscal quarter and year from transcript text.

        Args:
            text: Transcript text.
            filing_date: Filing date string (YYYY-MM-DD).

        Returns:
            Dict with 'quarter' and 'fiscal_year' keys.
        """
        q_match = re.search(
            r"(?:Q([1-4])|(?:first|second|third|fourth)\s+quarter)"
            r"(?:\s+(?:fiscal\s+year\s+)?(\d{4}))?",
            text[:2000],
            re.IGNORECASE,
        )

        quarter = ""
        fiscal_year = filing_date[:4] if filing_date else ""

        if q_match:
            if q_match.group(1):
                quarter = f"Q{q_match.group(1)}"
            else:
                word = q_match.group(0).split()[0].lower()
                qmap = {"first": "Q1", "second": "Q2", "third": "Q3", "fourth": "Q4"}
                quarter = qmap.get(word, "")
            if q_match.group(2):
                fiscal_year = q_match.group(2)

        return {"quarter": quarter, "fiscal_year": fiscal_year}

    def lazy_load(self) -> Iterator[Document]:
        """Lazily load earnings call transcripts as Documents.

        Yields:
            Document objects. If ``segment_transcripts`` is True, yields one
            Document per speaker segment; otherwise one per transcript.
        """
        cik = self._resolve_cik()
        filings = self._get_transcript_filings(cik)

        if not filings:
            logger.warning("No transcript filings found for CIK %s", cik)
            return

        for filing in filings:
            try:
                text = self._fetch_and_clean(filing["url"])
            except requests.RequestException as e:
                logger.error("Failed to fetch %s: %s", filing["url"], e)
                continue

            segments = self._parse_speakers(text)
            speakers = list({s.speaker for s in segments if s.speaker != "Unknown"})
            quarter_info = self._extract_quarter_info(text, filing["date"])

            base_metadata = {
                "source": filing["url"],
                "company_name": filing["company_name"],
                "ticker": self.ticker or "",
                "cik": cik,
                "filing_date": filing["date"],
                "filing_type": filing["form"],
                "accession_number": filing["accession"],
                "quarter": quarter_info["quarter"],
                "fiscal_year": quarter_info["fiscal_year"],
                "speakers": speakers,
                "document_type": "earnings_transcript",
            }

            if self.segment_transcripts:
                for seg in segments:
                    yield Document(
                        page_content=seg.content,
                        metadata={
                            **base_metadata,
                            "speaker": seg.speaker,
                            "speaker_title": seg.title,
                            "segment_type": seg.segment_type,
                        },
                    )
            else:
                full_text = "\n\n".join(
                    f"[{s.speaker} — {s.title}]\n{s.content}" for s in segments
                )
                yield Document(
                    page_content=full_text,
                    metadata=base_metadata,
                )

    async def alazy_load(self) -> Iterator[Document]:
        """Async lazy load earnings call transcripts.

        Returns:
            Iterator of Document objects.
        """
        cik = self._resolve_cik()
        filings = self._get_transcript_filings(cik)

        if not filings:
            return

        async with aiohttp.ClientSession(headers=self._headers()) as session:
            for filing in filings:
                try:
                    await asyncio.sleep(SEC_RATE_LIMIT_DELAY)
                    async with session.get(
                        filing["url"],
                        timeout=aiohttp.ClientTimeout(total=60),
                    ) as resp:
                        resp.raise_for_status()
                        raw = await resp.text()
                except Exception as e:
                    logger.error("Async fetch failed for %s: %s", filing["url"], e)
                    continue

                if raw.strip().startswith("<"):
                    soup = BeautifulSoup(raw, "lxml")
                    for el in soup(["script", "style"]):
                        el.decompose()
                    text = soup.get_text(separator="\n")
                    lines = [ln.strip() for ln in text.splitlines()]
                    text = "\n".join(ln for ln in lines if ln)
                    text = re.sub(r"\n{3,}", "\n\n", text).strip()
                else:
                    text = raw

                segments = self._parse_speakers(text)
                speakers = list({s.speaker for s in segments if s.speaker != "Unknown"})
                quarter_info = self._extract_quarter_info(text, filing["date"])

                base_metadata = {
                    "source": filing["url"],
                    "company_name": filing["company_name"],
                    "ticker": self.ticker or "",
                    "cik": cik,
                    "filing_date": filing["date"],
                    "filing_type": filing["form"],
                    "accession_number": filing["accession"],
                    "quarter": quarter_info["quarter"],
                    "fiscal_year": quarter_info["fiscal_year"],
                    "speakers": speakers,
                    "document_type": "earnings_transcript",
                }

                if self.segment_transcripts:
                    for seg in segments:
                        yield Document(
                            page_content=seg.content,
                            metadata={
                                **base_metadata,
                                "speaker": seg.speaker,
                                "speaker_title": seg.title,
                                "segment_type": seg.segment_type,
                            },
                        )
                else:
                    full_text = "\n\n".join(
                        f"[{s.speaker} — {s.title}]\n{s.content}" for s in segments
                    )
                    yield Document(page_content=full_text, metadata=base_metadata)
