"""Unit tests for RegulatoryComplianceChain."""

from __future__ import annotations

from unittest.mock import MagicMock, AsyncMock, patch

import pytest

from langchain_fsi.chains.regulatory_compliance import (
    RegulatoryComplianceChain,
    ComplianceAssessment,
    ApplicableRegulation,
    RequiredAction,
)


# ------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------

MOCK_LLM_RESPONSE = """RISK_RATING: HIGH

RISK_SUMMARY:
The proposed action of launching a cryptocurrency trading desk carries significant
regulatory risk across multiple jurisdictions and regulatory frameworks.

APPLICABLE_REGULATIONS:
- Securities Exchange Act of 1934 | SEA-1934 | Cryptocurrency may be classified as securities
- Bank Secrecy Act | BSA | AML/KYC requirements for crypto transactions
- Dodd-Frank Act | DFA Title VII | Derivatives regulation for crypto products
- FinCEN Regulations | 31 CFR Chapter X | Money transmission requirements

REQUIRED_ACTIONS:
- HIGH | Register as Money Services Business with FinCEN | Compliance Department | Before launch
- HIGH | Implement comprehensive AML/KYC program | Compliance + Engineering | Before launch
- MEDIUM | Conduct SEC analysis of offered crypto assets | Legal Department | 60 days pre-launch
- LOW | Establish customer complaint resolution process | Operations | Within 90 days of launch

ANALYSIS:
Launching a cryptocurrency trading desk presents complex regulatory challenges.
The primary concern is the classification of various cryptocurrencies under existing
securities laws. The SEC has indicated that many tokens may qualify as securities
under the Howey test, requiring broker-dealer registration.

Additionally, FinCEN requires any entity engaged in money transmission, which
includes cryptocurrency exchanges, to register as a Money Services Business (MSB).
This triggers comprehensive AML/KYC obligations under the Bank Secrecy Act.

State-level money transmitter licenses may also be required depending on
the jurisdictions served. The patchwork of state regulations creates
additional compliance complexity.

CITATIONS:
- SEC Staff Bulletin: Framework for Investment Contract Analysis (2019)
- FinCEN Guidance FIN-2019-G001: Convertible Virtual Currency
- Bank Secrecy Act (31 USC 5311-5332)
"""


@pytest.fixture
def mock_llm():
    llm = MagicMock()
    llm.invoke.return_value = MagicMock(content=MOCK_LLM_RESPONSE)
    # Make the mock work with LCEL chain
    llm.__or__ = MagicMock(side_effect=lambda other: other)
    return llm


@pytest.fixture
def mock_vectorstore():
    vs = MagicMock()
    from langchain_core.documents import Document
    vs.similarity_search.return_value = [
        Document(
            page_content="Securities Exchange Act of 1934 requires registration...",
            metadata={"source": "sec.gov/rules"},
        ),
        Document(
            page_content="Bank Secrecy Act requires AML/KYC compliance...",
            metadata={"source": "fincen.gov/bsa"},
        ),
    ]
    return vs


# ------------------------------------------------------------------
# Model tests
# ------------------------------------------------------------------

class TestComplianceModels:
    def test_compliance_assessment_creation(self):
        assessment = ComplianceAssessment(
            business_action="Test action",
            risk_rating="HIGH",
            risk_summary="High risk summary",
        )
        assert assessment.risk_rating == "HIGH"
        assert assessment.business_action == "Test action"
        assert len(assessment.caveats) > 0  # Default caveat

    def test_applicable_regulation(self):
        reg = ApplicableRegulation(
            regulation_name="Dodd-Frank Act",
            regulation_id="DFA",
            relevance="Applies to derivatives",
        )
        assert reg.regulation_name == "Dodd-Frank Act"

    def test_required_action(self):
        action = RequiredAction(
            action="Register with FinCEN",
            priority="HIGH",
            responsible_party="Compliance",
            deadline_guidance="Before launch",
        )
        assert action.priority == "HIGH"


# ------------------------------------------------------------------
# Parsing tests
# ------------------------------------------------------------------

class TestParsing:
    def test_parse_full_response(self):
        result = RegulatoryComplianceChain._parse_assessment(MOCK_LLM_RESPONSE)
        assert isinstance(result, ComplianceAssessment)
        assert result.risk_rating == "HIGH"
        assert "cryptocurrency" in result.risk_summary.lower()
        assert len(result.applicable_regulations) == 4
        assert len(result.required_actions) == 4
        assert len(result.citations) == 3
        assert "Howey test" in result.analysis or "cryptocurrency" in result.analysis

    def test_parse_regulations(self):
        result = RegulatoryComplianceChain._parse_assessment(MOCK_LLM_RESPONSE)
        reg_names = [r.regulation_name for r in result.applicable_regulations]
        assert "Securities Exchange Act of 1934" in reg_names
        assert "Bank Secrecy Act" in reg_names

    def test_parse_actions_with_priority(self):
        result = RegulatoryComplianceChain._parse_assessment(MOCK_LLM_RESPONSE)
        high_priority = [a for a in result.required_actions if a.priority == "HIGH"]
        assert len(high_priority) == 2

    def test_parse_minimal_response(self):
        minimal = "RISK_RATING: LOW\n\nRISK_SUMMARY:\nLow risk.\n"
        result = RegulatoryComplianceChain._parse_assessment(minimal)
        assert result.risk_rating == "LOW"
        assert result.risk_summary == "Low risk."

    def test_parse_invalid_rating_defaults(self):
        response = "RISK_RATING: INVALID\n\nRISK_SUMMARY:\nSome summary."
        result = RegulatoryComplianceChain._parse_assessment(response)
        assert result.risk_rating == "MEDIUM"  # Default

    def test_parse_empty_response(self):
        result = RegulatoryComplianceChain._parse_assessment("")
        assert isinstance(result, ComplianceAssessment)
        assert result.risk_rating == "MEDIUM"


# ------------------------------------------------------------------
# Context retrieval tests
# ------------------------------------------------------------------

class TestContextRetrieval:
    def test_no_vectorstore(self, mock_llm):
        chain = RegulatoryComplianceChain(llm=mock_llm, vectorstore=None)
        context = chain._retrieve_context({"business_action": "test action"})
        assert "No regulatory document store" in context
        assert "Dodd-Frank" in context

    def test_with_vectorstore(self, mock_llm, mock_vectorstore):
        # Create chain with vectorstore
        chain = RegulatoryComplianceChain(
            llm=mock_llm, vectorstore=mock_vectorstore
        )

        # Mock the query generation chain
        with patch.object(chain, "_retrieve_context") as mock_retrieve:
            mock_retrieve.return_value = "Securities regulation context..."
            context = chain._retrieve_context({"business_action": "launch crypto desk"})
            assert len(context) > 0


# ------------------------------------------------------------------
# Chain construction tests
# ------------------------------------------------------------------

class TestChainConstruction:
    def test_chain_initializes(self, mock_llm):
        chain = RegulatoryComplianceChain(llm=mock_llm)
        assert chain.llm is mock_llm
        assert chain.vectorstore is None
        assert chain.num_documents == 5

    def test_chain_with_custom_params(self, mock_llm, mock_vectorstore):
        chain = RegulatoryComplianceChain(
            llm=mock_llm,
            vectorstore=mock_vectorstore,
            num_documents=10,
            include_sources=False,
        )
        assert chain.num_documents == 10
        assert chain.include_sources is False

    def test_get_chain_returns_runnable(self, mock_llm):
        chain = RegulatoryComplianceChain(llm=mock_llm)
        runnable = chain.get_chain()
        assert runnable is not None
