"""Unit tests for SECEdgarLoader."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

from langchain_fsi.document_loaders.sec_edgar import (
    SECEdgarLoader,
    FilingMetadata,
    XBRLFact,
)
from langchain_fsi._edgar_utils import (
    EDGAR_COMPANY_TICKERS_URL,
    EDGAR_SUBMISSIONS_URL,
    clean_html,
)


# ------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------

MOCK_TICKERS_JSON = {
    "0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."},
    "1": {"cik_str": 789019, "ticker": "MSFT", "title": "Microsoft Corporation"},
}

MOCK_SUBMISSIONS_JSON = {
    "cik": "0000320193",
    "name": "Apple Inc.",
    "tickers": ["AAPL"],
    "filings": {
        "recent": {
            "form": ["10-K", "10-Q", "8-K", "10-K"],
            "filingDate": ["2024-11-01", "2024-08-02", "2024-07-01", "2023-11-03"],
            "accessionNumber": [
                "0000320193-24-000123",
                "0000320193-24-000100",
                "0000320193-24-000090",
                "0000320193-23-000456",
            ],
            "primaryDocument": [
                "aapl-20240928.htm",
                "aapl-20240629.htm",
                "aapl-8k.htm",
                "aapl-20230930.htm",
            ],
            "reportDate": ["2024-09-28", "2024-06-29", "", "2023-09-30"],
        }
    },
}

MOCK_FILING_HTML = """
<html>
<head><title>10-K Filing</title></head>
<body>
<h1>Apple Inc. Annual Report</h1>
<p>For the fiscal year ended September 28, 2024</p>
<p>Total net sales: $391,035 million</p>
<p>Net income: $93,736 million</p>
</body>
</html>
"""

MOCK_XBRL_JSON = {
    "facts": {
        "us-gaap": {
            "Revenue": {
                "units": {
                    "USD": [
                        {
                            "val": 391035000000,
                            "start": "2023-10-01",
                            "end": "2024-09-28",
                        }
                    ]
                }
            },
            "NetIncomeLoss": {
                "units": {
                    "USD": [
                        {
                            "val": 93736000000,
                            "start": "2023-10-01",
                            "end": "2024-09-28",
                        }
                    ]
                }
            },
        }
    }
}


@pytest.fixture
def mock_responses():
    """Set up mocked HTTP responses.

    Patches ``requests`` in both the sec_edgar module (for direct calls like
    _fetch_filing_content) and the _edgar_utils module (for shared helpers like
    resolve_cik and fetch_submissions).  Both patches share the same mock so
    tests can configure ``mock.get`` once.
    """
    with (
        patch("langchain_fsi.document_loaders.sec_edgar.requests") as mock_req,
        patch("langchain_fsi._edgar_utils.requests", mock_req),
        patch("langchain_fsi._edgar_utils.time.sleep"),
    ):
        yield mock_req


@pytest.fixture
def loader():
    """Create a loader instance with rate limiting disabled."""
    l = SECEdgarLoader(
        ticker="AAPL",
        filing_type="10-K",
        num_filings=2,
        user_agent="test/1.0 test@test.com",
    )
    return l


# ------------------------------------------------------------------
# Validation tests
# ------------------------------------------------------------------

class TestSECEdgarLoaderValidation:
    """Test input validation."""

    def test_requires_at_least_one_identifier(self):
        with pytest.raises(ValueError, match="At least one"):
            SECEdgarLoader(filing_type="10-K")

    def test_accepts_ticker(self):
        loader = SECEdgarLoader(ticker="AAPL")
        assert loader.ticker == "AAPL"

    def test_accepts_cik(self):
        loader = SECEdgarLoader(cik="0000320193")
        assert loader.cik == "0000320193"

    def test_accepts_company_name(self):
        loader = SECEdgarLoader(company_name="Apple Inc.")
        assert loader.company_name == "Apple Inc."

    def test_default_filing_type(self):
        loader = SECEdgarLoader(ticker="AAPL")
        assert loader.filing_type == "10-K"

    def test_default_num_filings(self):
        loader = SECEdgarLoader(ticker="AAPL")
        assert loader.num_filings == 5


# ------------------------------------------------------------------
# CIK resolution tests
# ------------------------------------------------------------------

class TestCIKResolution:
    """Test CIK number resolution."""

    def test_resolve_cik_from_cik(self):
        loader = SECEdgarLoader(cik="320193")
        assert loader._resolve_cik() == "0000320193"

    def test_resolve_cik_pads_zeros(self):
        loader = SECEdgarLoader(cik="123")
        assert loader._resolve_cik() == "0000000123"

    def test_resolve_cik_from_ticker(self, mock_responses):
        mock_resp = MagicMock()
        mock_resp.json.return_value = MOCK_TICKERS_JSON
        mock_resp.raise_for_status.return_value = None
        mock_responses.get.return_value = mock_resp

        loader = SECEdgarLoader(ticker="AAPL")

        cik = loader._resolve_cik()
        assert cik == "0000320193"

    def test_resolve_cik_ticker_not_found(self, mock_responses):
        mock_resp = MagicMock()
        mock_resp.json.return_value = MOCK_TICKERS_JSON
        mock_resp.raise_for_status.return_value = None
        mock_responses.get.return_value = mock_resp

        loader = SECEdgarLoader(ticker="INVALID")

        with pytest.raises(ValueError, match="not found"):
            loader._resolve_cik()


# ------------------------------------------------------------------
# Filing metadata tests
# ------------------------------------------------------------------

class TestFilingMetadataRetrieval:
    """Test filing metadata retrieval."""

    def test_get_filing_metadata(self, mock_responses):
        mock_resp = MagicMock()
        mock_resp.json.return_value = MOCK_SUBMISSIONS_JSON
        mock_resp.raise_for_status.return_value = None
        mock_responses.get.return_value = mock_resp

        loader = SECEdgarLoader(cik="0000320193", filing_type="10-K", num_filings=2)

        filings = loader._get_filing_metadata_list("0000320193")

        assert len(filings) == 2
        assert filings[0].filing_type == "10-K"
        assert filings[0].filing_date == "2024-11-01"
        assert filings[0].company_name == "Apple Inc."
        assert filings[0].accession_number == "0000320193-24-000123"

    def test_filing_metadata_date_filter(self, mock_responses):
        mock_resp = MagicMock()
        mock_resp.json.return_value = MOCK_SUBMISSIONS_JSON
        mock_resp.raise_for_status.return_value = None
        mock_responses.get.return_value = mock_resp

        loader = SECEdgarLoader(
            cik="0000320193",
            filing_type="10-K",
            num_filings=10,
            start_date="2024-01-01",
        )

        filings = loader._get_filing_metadata_list("0000320193")

        assert len(filings) == 1
        assert filings[0].filing_date == "2024-11-01"

    def test_filing_metadata_model(self):
        meta = FilingMetadata(
            accession_number="0000320193-24-000123",
            filing_type="10-K",
            filing_date="2024-11-01",
            company_name="Apple Inc.",
            cik="0000320193",
            period_of_report="2024-09-28",
        )
        assert meta.filing_type == "10-K"
        d = meta.model_dump()
        assert "accession_number" in d


# ------------------------------------------------------------------
# HTML cleaning tests
# ------------------------------------------------------------------

class TestHTMLCleaning:
    """Test HTML content cleaning."""

    def test_clean_html_removes_tags(self):
        html = "<html><body><p>Hello</p><p>World</p></body></html>"
        result = clean_html(html)
        assert "Hello" in result
        assert "World" in result
        assert "<p>" not in result

    def test_clean_html_removes_scripts(self):
        html = "<html><script>alert('x')</script><body>Content</body></html>"
        result = clean_html(html)
        assert "alert" not in result
        assert "Content" in result

    def test_clean_html_collapses_whitespace(self):
        html = "<html><body><p>A</p><br><br><br><br><p>B</p></body></html>"
        result = clean_html(html)
        assert "\n\n\n" not in result


# ------------------------------------------------------------------
# XBRL tests
# ------------------------------------------------------------------

class TestXBRLParsing:
    """Test XBRL data parsing."""

    def test_format_xbrl_section_empty(self):
        loader = SECEdgarLoader(ticker="AAPL")
        result = loader._format_xbrl_section([])
        assert result == ""

    def test_format_xbrl_section(self):
        facts = [
            XBRLFact(
                concept="us-gaap:Revenue",
                value="391035000000",
                unit="USD",
                period_start="2023-10-01",
                period_end="2024-09-28",
            ),
        ]
        loader = SECEdgarLoader(ticker="AAPL")
        result = loader._format_xbrl_section(facts)
        assert "XBRL STRUCTURED DATA" in result
        assert "Revenue" in result
        assert "391035000000" in result

    def test_xbrl_fact_model(self):
        fact = XBRLFact(
            concept="us-gaap:Assets",
            value="352583000000",
            unit="USD",
            period_instant="2024-09-28",
        )
        assert fact.concept == "us-gaap:Assets"
        assert fact.period_instant == "2024-09-28"


# ------------------------------------------------------------------
# Full load tests
# ------------------------------------------------------------------

class TestLazyLoad:
    """Test the lazy_load method."""

    def test_lazy_load_yields_documents(self, mock_responses):
        # First call: resolve CIK (tickers lookup)
        tickers_resp = MagicMock()
        tickers_resp.json.return_value = MOCK_TICKERS_JSON
        tickers_resp.raise_for_status.return_value = None

        # Second call: submissions
        submissions_resp = MagicMock()
        submissions_resp.json.return_value = MOCK_SUBMISSIONS_JSON
        submissions_resp.raise_for_status.return_value = None

        # Third+ calls: filing content
        filing_resp = MagicMock()
        filing_resp.text = MOCK_FILING_HTML
        filing_resp.headers = {"Content-Type": "text/html"}
        filing_resp.raise_for_status.return_value = None

        mock_responses.get.side_effect = [tickers_resp, submissions_resp, filing_resp, filing_resp]

        loader = SECEdgarLoader(
            ticker="AAPL",
            filing_type="10-K",
            num_filings=2,
        )


        docs = list(loader.lazy_load())
        assert len(docs) == 2
        assert all(isinstance(d, Document) for d in docs)
        assert "Apple" in docs[0].page_content
        assert docs[0].metadata["filing_type"] == "10-K"
        assert docs[0].metadata["company_name"] == "Apple Inc."
        assert docs[0].metadata["document_type"] == "filing"
        assert docs[0].metadata["source"].startswith("https://")

    def test_lazy_load_no_filings_found(self, mock_responses):
        tickers_resp = MagicMock()
        tickers_resp.json.return_value = MOCK_TICKERS_JSON
        tickers_resp.raise_for_status.return_value = None

        submissions_resp = MagicMock()
        submissions_resp.json.return_value = {
            "name": "Apple Inc.",
            "tickers": ["AAPL"],
            "filings": {"recent": {"form": [], "filingDate": [],
                                    "accessionNumber": [], "primaryDocument": [],
                                    "reportDate": []}},
        }
        submissions_resp.raise_for_status.return_value = None

        mock_responses.get.side_effect = [tickers_resp, submissions_resp]

        loader = SECEdgarLoader(ticker="AAPL", filing_type="10-K")


        docs = list(loader.lazy_load())
        assert len(docs) == 0
