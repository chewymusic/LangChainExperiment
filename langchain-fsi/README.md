# langchain-fsi

**LangChain community integration package for Financial Services (FSI)**

[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![LangChain](https://img.shields.io/badge/LangChain-community-orange.svg)](https://github.com/langchain-ai/langchain)

Purpose-built document loaders, tools, and chains for financial services AI workflows — SEC EDGAR filings, OFAC sanctions screening, ISO 20022 payments, financial ratio analysis, and regulatory compliance assessment.

## Installation

```bash
pip install langchain-fsi
```

For development:
```bash
pip install langchain-fsi[dev]
```

## Components

### Document Loaders

#### SECEdgarLoader

Load SEC EDGAR filings (10-K, 10-Q, 8-K, proxy statements) by ticker, CIK, or company name. Supports XBRL parsing for structured financial data extraction.

```python
from langchain_fsi import SECEdgarLoader

loader = SECEdgarLoader(
    ticker="AAPL",
    filing_type="10-K",
    num_filings=2,
    parse_xbrl=True,
    user_agent="YourApp your@email.com",
)
docs = loader.load()

print(docs[0].metadata["company_name"])   # "Apple Inc."
print(docs[0].metadata["filing_date"])     # "2024-11-01"
print(docs[0].metadata["period_of_report"])# "2024-09-28"
print(len(docs[0].page_content))           # Full filing text
```

**Features:**
- Lookup by ticker symbol, CIK number, or company name
- Date range filtering (`start_date`, `end_date`)
- XBRL structured data extraction via SEC XBRL API
- Filing exhibit/attachment loading
- Automatic SEC rate limiting (10 req/s)
- Rich metadata: company, CIK, filing date, period of report, accession number

#### EarningsCallTranscriptLoader

Load and parse earnings call transcripts from SEC 8-K/FWP filings with speaker segmentation.

```python
from langchain_fsi import EarningsCallTranscriptLoader

loader = EarningsCallTranscriptLoader(
    ticker="MSFT",
    num_transcripts=1,
    segment_transcripts=True,
    user_agent="YourApp your@email.com",
)
docs = loader.load()

for doc in docs:
    print(f"[{doc.metadata['segment_type']}] {doc.metadata['speaker']}")
    print(f"  {doc.page_content[:100]}...")
```

**Features:**
- Automatic transcript detection from 8-K and FWP filings
- Speaker identification with title/role extraction
- Prepared remarks vs. Q&A segmentation
- Analyst identification (external vs. management)
- Quarter and fiscal year extraction

#### ISO20022MessageLoader

Parse ISO 20022 XML payment messages (pain.001, pacs.008, camt.053) into structured documents.

```python
from langchain_fsi import ISO20022MessageLoader

loader = ISO20022MessageLoader(
    file_path="payment_instruction.xml",
    extract_transactions=True,
)
docs = loader.load()

print(docs[0].metadata["message_type"])    # "pain.001"
print(docs[0].metadata["amount"])          # "10000.00"
print(docs[0].metadata["currency"])        # "USD"
print(docs[0].metadata["creditor_name"])   # "Supplier Co."
```

**Features:**
- Supports pain.001, pacs.008, camt.053, and other ISO 20022 message types
- Per-transaction or per-message document creation
- Structured extraction: parties, amounts, currencies, remittance info
- File path, file list, or raw XML string input
- Namespace-agnostic parsing

### Tools

#### OFACSanctionsScreeningTool

Screen entities against the OFAC Specially Designated Nationals (SDN) list with fuzzy matching.

```python
from langchain_fsi import OFACSanctionsScreeningTool

tool = OFACSanctionsScreeningTool(
    sdn_entries=[...],  # Load from OFAC SDN list
    use_local_list=True,
)

result = tool.invoke({
    "name": "Banco Delta Asia",
    "entity_type": "entity",
    "country": "MO",
})
print(result)
# Returns match results with confidence scores and risk level
```

**Features:**
- Fuzzy name matching with configurable thresholds
- Entity type filtering (individual, entity, vessel)
- Country-based filtering
- Alias matching
- Risk level assessment (HIGH / MEDIUM / LOW / CLEAR)
- Local mode (offline) or API mode

#### FinancialRatioCalculatorTool

Calculate and explain 18 standard financial ratios from raw financial data.

```python
from langchain_fsi import FinancialRatioCalculatorTool

tool = FinancialRatioCalculatorTool()

result = tool.invoke({
    "ratios": ["pe_ratio", "roe", "current_ratio", "debt_to_equity"],
    "financial_data": {
        "market_price_per_share": 175.0,
        "earnings_per_share": 6.13,
        "net_income": 96_995_000_000,
        "shareholders_equity": 62_146_000_000,
        "current_assets": 135_405_000_000,
        "current_liabilities": 145_308_000_000,
        "total_debt": 111_088_000_000,
    }
})
print(result)
```

**Supported Ratios:**

| Category | Ratios |
|----------|--------|
| Valuation | P/E, P/B, EPS, Dividend Yield, PEG, EV/EBITDA, FCF Yield |
| Profitability | ROE, ROA, Gross Margin, Operating Margin, Net Margin |
| Liquidity | Current Ratio, Quick Ratio |
| Leverage | Debt-to-Equity, Interest Coverage |
| Efficiency | Asset Turnover, Inventory Turnover |

Each ratio includes a natural language interpretation explaining what the value indicates about the company's financial health.

### Chains

#### RegulatoryComplianceChain

LCEL chain that assesses compliance implications of business actions using RAG.

```python
from langchain_fsi import RegulatoryComplianceChain
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4", temperature=0)

chain = RegulatoryComplianceChain(
    llm=llm,
    vectorstore=None,  # Or pass a vectorstore with regulatory documents
)

assessment = chain.invoke({
    "business_action": "Launch a cryptocurrency trading desk for institutional clients"
})

print(f"Risk Rating: {assessment.risk_rating}")
print(f"Summary: {assessment.risk_summary}")

for reg in assessment.applicable_regulations:
    print(f"  - {reg.regulation_name}: {reg.relevance}")

for action in assessment.required_actions:
    print(f"  [{action.priority}] {action.action}")
```

**Features:**
- LCEL chain composition (composable with other LangChain chains)
- Optional RAG with vector store of regulatory documents
- Structured output: `ComplianceAssessment` Pydantic model
- Risk rating, applicable regulations, required actions, citations
- Async support via `ainvoke()`
- Works with any LangChain-compatible LLM

## End-to-End Example

See [`examples/financial_analysis_pipeline.ipynb`](examples/financial_analysis_pipeline.ipynb) for a complete walkthrough:

1. Load Apple's 10-K filing from SEC EDGAR
2. Parse earnings call transcripts with speaker segmentation
3. Process ISO 20022 payment messages
4. Calculate financial ratios with interpretations
5. Screen payment counterparties against OFAC sanctions
6. Run compliance assessment on a proposed business action

## Architecture

```
langchain-fsi/
├── langchain_fsi/
│   ├── __init__.py                    # Public API exports
│   ├── document_loaders/
│   │   ├── sec_edgar.py               # SECEdgarLoader
│   │   ├── earnings_transcripts.py    # EarningsCallTranscriptLoader
│   │   └── iso20022.py                # ISO20022MessageLoader
│   ├── tools/
│   │   ├── ofac_screening.py          # OFACSanctionsScreeningTool
│   │   └── financial_ratios.py        # FinancialRatioCalculatorTool
│   └── chains/
│       └── regulatory_compliance.py   # RegulatoryComplianceChain
├── tests/
│   ├── unit/                          # Unit tests (145 tests)
│   └── integration/                   # Integration tests (mocked APIs)
├── examples/
│   └── financial_analysis_pipeline.ipynb
├── pyproject.toml
├── README.md
└── LICENSE
```

## Development

```bash
# Clone and install
git clone https://github.com/langchain-ai/langchain-fsi.git
cd langchain-fsi
pip install -e ".[dev]"

# Run tests
pytest tests/unit/ -v                    # Unit tests
pytest tests/integration/ -v             # Integration tests
pytest tests/ -v --cov=langchain_fsi     # All tests with coverage

# Lint
ruff check langchain_fsi/
mypy langchain_fsi/
```

## SEC EDGAR Usage Notes

The SEC requires a User-Agent header identifying your application and providing contact information. Always set the `user_agent` parameter:

```python
loader = SECEdgarLoader(
    ticker="AAPL",
    user_agent="CompanyName AdminContact@company.com",
)
```

The loaders automatically respect SEC's 10 requests/second rate limit.

## License

MIT — see [LICENSE](LICENSE).
