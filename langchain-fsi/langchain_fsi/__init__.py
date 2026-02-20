"""langchain-fsi: LangChain community integration package for Financial Services.

Provides document loaders, tools, and chains purpose-built for FSI workflows
including SEC EDGAR filings, OFAC sanctions screening, ISO 20022 payments,
financial ratio analysis, and regulatory compliance assessment.
"""

from importlib.metadata import version

from langchain_fsi.chains import ComplianceAssessment, RegulatoryComplianceChain
from langchain_fsi.document_loaders import (
    EarningsCallTranscriptLoader,
    ISO20022MessageLoader,
    SECEdgarLoader,
)
from langchain_fsi.tools import FinancialRatioCalculatorTool, OFACSanctionsScreeningTool

__version__ = version("langchain-fsi")

__all__ = [
    # Document Loaders
    "SECEdgarLoader",
    "EarningsCallTranscriptLoader",
    "ISO20022MessageLoader",
    # Tools
    "OFACSanctionsScreeningTool",
    "FinancialRatioCalculatorTool",
    # Chains
    "RegulatoryComplianceChain",
    "ComplianceAssessment",
]
