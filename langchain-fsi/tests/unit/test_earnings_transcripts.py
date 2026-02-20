"""Unit tests for EarningsCallTranscriptLoader."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

from langchain_fsi.document_loaders.earnings_transcripts import (
    EarningsCallTranscriptLoader,
    TranscriptSegment,
    SPEAKER_PATTERN,
)


# ------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------

MOCK_TICKERS_JSON = {
    "0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."},
}

MOCK_SUBMISSIONS_JSON = {
    "name": "Apple Inc.",
    "filings": {
        "recent": {
            "form": ["8-K", "10-K", "8-K"],
            "filingDate": ["2024-11-01", "2024-10-30", "2024-08-01"],
            "accessionNumber": [
                "0000320193-24-000200",
                "0000320193-24-000199",
                "0000320193-24-000180",
            ],
            "primaryDocument": ["ea-call.htm", "10k.htm", "ea-q3.htm"],
            "primaryDocDescription": [
                "Q4 2024 Earnings Call Transcript",
                "Annual Report",
                "Q3 Results Conference Call",
            ],
        }
    },
}

MOCK_TRANSCRIPT_HTML = """
<html><body>
<h1>Apple Inc. Q4 2024 Earnings Call</h1>

<p>Tim Cook - Chief Executive Officer</p>
<p>Good afternoon everyone. We had an outstanding quarter with revenue
reaching new highs across all segments.</p>

<p>Luca Maestri - Chief Financial Officer</p>
<p>Revenue for the quarter was $94.9 billion, up 6% year over year.
Services revenue reached an all-time record.</p>

<h2>Questions and Answers</h2>

<p>Amit Daryanani - Analyst, Evercore ISI</p>
<p>Can you talk about the trajectory of iPhone revenue and what
you're seeing in terms of upgrade rates?</p>

<p>Tim Cook - Chief Executive Officer</p>
<p>iPhone had a very strong quarter. We saw double-digit growth
in several key markets.</p>
</body></html>
"""


@pytest.fixture
def mock_responses():
    with patch("langchain_fsi.document_loaders.earnings_transcripts.requests") as mock_req:
        yield mock_req


@pytest.fixture
def loader():
    l = EarningsCallTranscriptLoader(
        ticker="AAPL",
        num_transcripts=1,
        user_agent="test/1.0 test@test.com",
    )
    l._rate_limit = lambda: None
    return l


# ------------------------------------------------------------------
# Validation tests
# ------------------------------------------------------------------

class TestEarningsLoaderValidation:
    def test_requires_identifier(self):
        with pytest.raises(ValueError, match="At least one"):
            EarningsCallTranscriptLoader()

    def test_accepts_ticker(self):
        loader = EarningsCallTranscriptLoader(ticker="AAPL")
        assert loader.ticker == "AAPL"

    def test_accepts_cik(self):
        loader = EarningsCallTranscriptLoader(cik="0000320193")
        assert loader.cik == "0000320193"


# ------------------------------------------------------------------
# Parsing tests
# ------------------------------------------------------------------

class TestTranscriptParsing:
    def test_speaker_pattern_matches(self):
        text = "Tim Cook - Chief Executive Officer"
        match = SPEAKER_PATTERN.search(text)
        assert match is not None
        assert match.group(1).strip() == "Tim Cook"
        assert "Chief Executive Officer" in match.group(2)

    def test_speaker_pattern_with_comma(self):
        text = "Luca Maestri, Chief Financial Officer"
        match = SPEAKER_PATTERN.search(text)
        assert match is not None
        assert match.group(1).strip() == "Luca Maestri"

    def test_detect_qa_start(self, loader):
        text = "Prepared remarks here.\n\nQuestions and Answers\n\nAnalyst question."
        idx = loader._detect_qa_start(text)
        assert idx > 0

    def test_detect_qa_start_not_found(self, loader):
        text = "This is just a plain prepared remarks section with no special markers."
        idx = loader._detect_qa_start(text)
        assert idx == -1

    def test_parse_speakers_no_match(self, loader):
        text = "This is just plain text with no speaker headers."
        segments = loader._parse_speakers(text)
        assert len(segments) == 1
        assert segments[0].speaker == "Unknown"
        assert segments[0].segment_type == "prepared_remarks"

    def test_extract_quarter_info(self, loader):
        text = "Apple Inc. Q4 2024 Earnings Conference Call"
        info = loader._extract_quarter_info(text, "2024-11-01")
        assert info["quarter"] == "Q4"
        assert info["fiscal_year"] == "2024"

    def test_extract_quarter_info_word_form(self, loader):
        text = "Results for the third quarter of fiscal year 2024"
        info = loader._extract_quarter_info(text, "2024-07-30")
        assert info["quarter"] == "Q3"

    def test_extract_quarter_info_no_match(self, loader):
        text = "Some random text without quarter info"
        info = loader._extract_quarter_info(text, "2024-07-30")
        assert info["quarter"] == ""
        assert info["fiscal_year"] == "2024"


# ------------------------------------------------------------------
# Segment model tests
# ------------------------------------------------------------------

class TestTranscriptSegment:
    def test_segment_creation(self):
        seg = TranscriptSegment(
            speaker="Tim Cook",
            title="CEO",
            segment_type="prepared_remarks",
            content="Strong quarter.",
        )
        assert seg.speaker == "Tim Cook"
        assert seg.segment_type == "prepared_remarks"


# ------------------------------------------------------------------
# Load tests
# ------------------------------------------------------------------

class TestLazyLoad:
    def test_lazy_load_with_segmentation(self, mock_responses):
        tickers_resp = MagicMock()
        tickers_resp.json.return_value = MOCK_TICKERS_JSON
        tickers_resp.raise_for_status.return_value = None

        submissions_resp = MagicMock()
        submissions_resp.json.return_value = MOCK_SUBMISSIONS_JSON
        submissions_resp.raise_for_status.return_value = None

        transcript_resp = MagicMock()
        transcript_resp.text = MOCK_TRANSCRIPT_HTML
        transcript_resp.raise_for_status.return_value = None

        mock_responses.get.side_effect = [tickers_resp, submissions_resp, transcript_resp]

        loader = EarningsCallTranscriptLoader(
            ticker="AAPL",
            num_transcripts=1,
            segment_transcripts=True,
        )
        loader._rate_limit = lambda: None

        docs = list(loader.lazy_load())
        assert len(docs) >= 1
        assert all(isinstance(d, Document) for d in docs)
        assert docs[0].metadata["document_type"] == "earnings_transcript"

    def test_lazy_load_without_segmentation(self, mock_responses):
        tickers_resp = MagicMock()
        tickers_resp.json.return_value = MOCK_TICKERS_JSON
        tickers_resp.raise_for_status.return_value = None

        submissions_resp = MagicMock()
        submissions_resp.json.return_value = MOCK_SUBMISSIONS_JSON
        submissions_resp.raise_for_status.return_value = None

        transcript_resp = MagicMock()
        transcript_resp.text = MOCK_TRANSCRIPT_HTML
        transcript_resp.raise_for_status.return_value = None

        mock_responses.get.side_effect = [tickers_resp, submissions_resp, transcript_resp]

        loader = EarningsCallTranscriptLoader(
            ticker="AAPL",
            num_transcripts=1,
            segment_transcripts=False,
        )
        loader._rate_limit = lambda: None

        docs = list(loader.lazy_load())
        assert len(docs) == 1
        assert docs[0].metadata["document_type"] == "earnings_transcript"
        assert docs[0].metadata["ticker"] == "AAPL"

    def test_lazy_load_no_filings(self, mock_responses):
        tickers_resp = MagicMock()
        tickers_resp.json.return_value = MOCK_TICKERS_JSON
        tickers_resp.raise_for_status.return_value = None

        submissions_resp = MagicMock()
        submissions_resp.json.return_value = {
            "name": "Apple",
            "filings": {"recent": {
                "form": [], "filingDate": [],
                "accessionNumber": [], "primaryDocument": [],
                "primaryDocDescription": [],
            }},
        }
        submissions_resp.raise_for_status.return_value = None

        mock_responses.get.side_effect = [tickers_resp, submissions_resp]

        loader = EarningsCallTranscriptLoader(ticker="AAPL")
        loader._rate_limit = lambda: None

        docs = list(loader.lazy_load())
        assert len(docs) == 0
