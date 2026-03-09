"""Integration tests for SECEdgarLoader (mocked API responses).

These tests simulate the full loading workflow with realistic mock data,
testing component integration without hitting real APIs.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

from langchain_fsi.document_loaders.sec_edgar import SECEdgarLoader


MOCK_TICKERS = {
    "0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."},
    "1": {"cik_str": 789019, "ticker": "MSFT", "title": "Microsoft Corporation"},
    "2": {"cik_str": 1318605, "ticker": "TSLA", "title": "Tesla, Inc."},
}

MOCK_APPLE_SUBMISSIONS = {
    "cik": "0000320193",
    "name": "Apple Inc.",
    "tickers": ["AAPL"],
    "filings": {
        "recent": {
            "form": ["10-K", "10-Q", "10-Q", "10-Q", "10-K"],
            "filingDate": [
                "2024-11-01", "2024-08-02", "2024-05-03",
                "2024-02-02", "2023-11-03",
            ],
            "accessionNumber": [
                "0000320193-24-000123", "0000320193-24-000100",
                "0000320193-24-000080", "0000320193-24-000050",
                "0000320193-23-000120",
            ],
            "primaryDocument": [
                "aapl-20240928.htm", "aapl-20240629.htm",
                "aapl-20240330.htm", "aapl-20231230.htm",
                "aapl-20230930.htm",
            ],
            "reportDate": [
                "2024-09-28", "2024-06-29", "2024-03-30",
                "2023-12-30", "2023-09-30",
            ],
        }
    },
}

MOCK_10K_HTML = """
<!DOCTYPE html>
<html>
<head><title>Apple Inc. 10-K</title></head>
<body>
<div class="body">
<h1>UNITED STATES SECURITIES AND EXCHANGE COMMISSION</h1>
<h2>FORM 10-K</h2>
<h3>ANNUAL REPORT</h3>

<p><b>Apple Inc.</b></p>
<p>For the fiscal year ended September 28, 2024</p>

<h2>PART I</h2>
<h3>Item 1. Business</h3>
<p>Apple Inc. designs, manufactures and markets smartphones, personal computers,
tablets, wearables and accessories, and sells a variety of related services.</p>

<h3>Item 1A. Risk Factors</h3>
<p>The Company's operations and performance depend significantly on worldwide
economic conditions and their impact on levels of consumer spending.</p>

<h2>PART II</h2>
<h3>Item 7. Management's Discussion and Analysis</h3>
<p>Total net revenue was $391.0 billion compared to $383.3 billion in fiscal 2023.
Products revenue was $298.1 billion and Services revenue was $96.2 billion.</p>

<h3>Item 8. Financial Statements</h3>
<p>Net income: $93,736 million</p>
<p>Total assets: $352,583 million</p>
<p>Shareholders' equity: $62,146 million</p>
</div>
</body>
</html>
"""

MOCK_XBRL = {
    "facts": {
        "us-gaap": {
            "Revenues": {
                "units": {
                    "USD": [
                        {"val": 391035000000, "start": "2023-10-01", "end": "2024-09-28"},
                        {"val": 383285000000, "start": "2022-10-01", "end": "2023-09-30"},
                    ]
                }
            },
            "NetIncomeLoss": {
                "units": {
                    "USD": [
                        {"val": 93736000000, "start": "2023-10-01", "end": "2024-09-28"},
                    ]
                }
            },
            "Assets": {
                "units": {
                    "USD": [
                        {"val": 352583000000, "end": "2024-09-28"},
                    ]
                }
            },
        }
    }
}


@pytest.fixture(autouse=True)
def _disable_rate_limit():
    """Disable SEC rate limiting for all integration tests."""
    with patch("langchain_fsi._edgar_utils.time.sleep"):
        yield


@pytest.fixture
def mock_requests():
    """Patch requests in both sec_edgar and _edgar_utils modules."""
    with (
        patch("langchain_fsi.document_loaders.sec_edgar.requests") as mock_req,
        patch("langchain_fsi._edgar_utils.requests", mock_req),
    ):
        yield mock_req


@pytest.mark.integration
class TestSECEdgarIntegration:
    """Integration tests that simulate full SEC EDGAR workflows."""

    def _setup_mocks(self, mock_req):
        """Configure mock responses for a full workflow."""
        tickers_resp = MagicMock()
        tickers_resp.json.return_value = MOCK_TICKERS
        tickers_resp.raise_for_status.return_value = None

        submissions_resp = MagicMock()
        submissions_resp.json.return_value = MOCK_APPLE_SUBMISSIONS
        submissions_resp.raise_for_status.return_value = None

        filing_resp = MagicMock()
        filing_resp.text = MOCK_10K_HTML
        filing_resp.headers = {"Content-Type": "text/html"}
        filing_resp.raise_for_status.return_value = None

        return [tickers_resp, submissions_resp, filing_resp, filing_resp]

    def test_full_load_by_ticker(self, mock_requests):
        mock_requests.get.side_effect = self._setup_mocks(mock_requests)

        loader = SECEdgarLoader(
            ticker="AAPL",
            filing_type="10-K",
            num_filings=1,
        )

        docs = loader.load()
        assert len(docs) == 1
        doc = docs[0]

        assert isinstance(doc, Document)
        assert "Apple" in doc.page_content
        assert doc.metadata["filing_type"] == "10-K"
        assert doc.metadata["company_name"] == "Apple Inc."
        assert doc.metadata["cik"] == "0000320193"
        assert doc.metadata["ticker"] == "AAPL"
        assert doc.metadata["filing_date"] == "2024-11-01"
        assert doc.metadata["period_of_report"] == "2024-09-28"
        assert doc.metadata["source"].startswith("https://")

    def test_full_load_by_cik(self, mock_requests):
        submissions_resp = MagicMock()
        submissions_resp.json.return_value = MOCK_APPLE_SUBMISSIONS
        submissions_resp.raise_for_status.return_value = None

        filing_resp = MagicMock()
        filing_resp.text = MOCK_10K_HTML
        filing_resp.headers = {"Content-Type": "text/html"}
        filing_resp.raise_for_status.return_value = None

        mock_requests.get.side_effect = [submissions_resp, filing_resp]

        loader = SECEdgarLoader(
            cik="0000320193",
            filing_type="10-K",
            num_filings=1,
        )

        docs = loader.load()
        assert len(docs) == 1
        assert "Apple" in docs[0].page_content

    def test_load_with_xbrl(self, mock_requests):
        tickers_resp = MagicMock()
        tickers_resp.json.return_value = MOCK_TICKERS
        tickers_resp.raise_for_status.return_value = None

        submissions_resp = MagicMock()
        submissions_resp.json.return_value = MOCK_APPLE_SUBMISSIONS
        submissions_resp.raise_for_status.return_value = None

        xbrl_resp = MagicMock()
        xbrl_resp.json.return_value = MOCK_XBRL
        xbrl_resp.raise_for_status.return_value = None

        filing_resp = MagicMock()
        filing_resp.text = MOCK_10K_HTML
        filing_resp.headers = {"Content-Type": "text/html"}
        filing_resp.raise_for_status.return_value = None

        mock_requests.get.side_effect = [tickers_resp, submissions_resp, xbrl_resp, filing_resp]

        loader = SECEdgarLoader(
            ticker="AAPL",
            filing_type="10-K",
            num_filings=1,
            parse_xbrl=True,
        )

        docs = loader.load()
        assert len(docs) == 1
        assert "XBRL STRUCTURED DATA" in docs[0].page_content
        assert "xbrl_fact_count" in docs[0].metadata

    def test_load_10q_with_date_filter(self, mock_requests):
        submissions_resp = MagicMock()
        submissions_resp.json.return_value = MOCK_APPLE_SUBMISSIONS
        submissions_resp.raise_for_status.return_value = None

        filing_resp = MagicMock()
        filing_resp.text = "<html><body>10-Q quarterly report content</body></html>"
        filing_resp.headers = {"Content-Type": "text/html"}
        filing_resp.raise_for_status.return_value = None

        mock_requests.get.side_effect = [submissions_resp, filing_resp, filing_resp, filing_resp]

        loader = SECEdgarLoader(
            cik="0000320193",
            filing_type="10-Q",
            num_filings=10,
            start_date="2024-01-01",
            end_date="2024-12-31",
        )

        docs = loader.load()
        assert len(docs) == 3  # Only Q1, Q2, Q3 of 2024
        for doc in docs:
            assert doc.metadata["filing_date"] >= "2024-01-01"
            assert doc.metadata["filing_date"] <= "2024-12-31"

    def test_html_cleaning_preserves_content(self, mock_requests):
        submissions_resp = MagicMock()
        submissions_resp.json.return_value = MOCK_APPLE_SUBMISSIONS
        submissions_resp.raise_for_status.return_value = None

        filing_resp = MagicMock()
        filing_resp.text = MOCK_10K_HTML
        filing_resp.headers = {"Content-Type": "text/html"}
        filing_resp.raise_for_status.return_value = None

        mock_requests.get.side_effect = [submissions_resp, filing_resp]

        loader = SECEdgarLoader(
            cik="0000320193",
            filing_type="10-K",
            num_filings=1,
        )

        docs = loader.load()
        content = docs[0].page_content

        assert "<html>" not in content
        assert "<script>" not in content
        assert "Annual Report" in content or "ANNUAL REPORT" in content
        assert "$391.0 billion" in content or "391.0 billion" in content
