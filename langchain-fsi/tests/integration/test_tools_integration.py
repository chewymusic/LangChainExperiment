"""Integration tests for OFAC and Financial Ratio tools."""

from __future__ import annotations

import pytest

from langchain_fsi.tools.ofac_screening import OFACSanctionsScreeningTool
from langchain_fsi.tools.financial_ratios import FinancialRatioCalculatorTool


SAMPLE_SDN_ENTRIES = [
    {
        "name": "BANCO DELTA ASIA SARL",
        "sdn_type": "Entity",
        "program": "NPWMD",
        "country": "Macau",
        "aliases": ["BDA", "Delta Asia Financial Group"],
        "addresses": ["Avenida de Amizade, Macau"],
        "ids": [],
        "title": "",
        "remarks": "Financial institution linked to proliferation financing.",
    },
    {
        "name": "PETROV, Ivan Sergeyevich",
        "sdn_type": "Individual",
        "program": "UKRAINE-EO13661",
        "country": "Russia",
        "aliases": ["Ivan Petrov", "Ivan S. Petrov"],
        "addresses": ["Moscow, Russia"],
        "ids": ["Passport: AB1234567"],
        "title": "Deputy Director",
        "remarks": "Subject to Ukraine/Russia-related sanctions.",
    },
    {
        "name": "IRANIAN SHIPPING LINES",
        "sdn_type": "Entity",
        "program": "IRAN",
        "country": "Iran",
        "aliases": ["IRISL", "Islamic Republic of Iran Shipping Lines"],
        "addresses": ["Tehran, Iran"],
        "ids": [],
        "title": "",
        "remarks": "State-owned shipping company.",
    },
]


@pytest.mark.integration
class TestOFACIntegration:
    """Integration tests for OFAC screening tool workflows."""

    @pytest.fixture
    def tool(self):
        return OFACSanctionsScreeningTool(
            sdn_entries=SAMPLE_SDN_ENTRIES,
            use_local_list=True,
        )

    def test_screening_workflow_clear(self, tool):
        result = tool.invoke({
            "name": "Jane Regular Person",
            "entity_type": "individual",
        })
        assert "CLEAR" in result or "No potential" in result

    def test_screening_workflow_match(self, tool):
        result = tool.invoke({
            "name": "Ivan Petrov",
            "entity_type": "individual",
            "country": "Russia",
        })
        assert "PETROV" in result or "Ivan" in result
        assert "match" in result.lower()

    def test_screening_entity(self, tool):
        result = tool.invoke({
            "name": "Banco Delta Asia",
            "entity_type": "entity",
        })
        assert "BANCO DELTA ASIA" in result or "Delta" in result

    def test_screening_with_alias(self, tool):
        result = tool.invoke({
            "name": "IRISL",
            "entity_type": "entity",
        })
        assert "IRANIAN SHIPPING" in result or "IRISL" in result

    def test_screening_returns_risk_level(self, tool):
        result = tool.invoke({
            "name": "Ivan Sergeyevich Petrov",
            "entity_type": "individual",
        })
        assert any(level in result for level in ["HIGH", "MEDIUM", "LOW", "CLEAR"])

    def test_batch_screening(self, tool):
        """Test screening multiple entities in sequence."""
        names = [
            ("Jane Smith", "individual"),
            ("Banco Delta Asia", "entity"),
            ("John Doe", "individual"),
        ]
        results = []
        for name, etype in names:
            result = tool.invoke({"name": name, "entity_type": etype})
            results.append(result)

        assert len(results) == 3
        # Banco Delta Asia should have matches, others may not
        assert any("match" in r.lower() for r in results)


@pytest.mark.integration
class TestFinancialRatiosIntegration:
    """Integration tests for financial ratio calculator workflows."""

    @pytest.fixture
    def tool(self):
        return FinancialRatioCalculatorTool()

    @pytest.fixture
    def apple_financials(self):
        return {
            "market_price_per_share": 175.0,
            "earnings_per_share": 6.13,
            "book_value_per_share": 4.25,
            "net_income": 96995000000,
            "total_assets": 352583000000,
            "total_liabilities": 290437000000,
            "shareholders_equity": 62146000000,
            "current_assets": 135405000000,
            "current_liabilities": 145308000000,
            "inventory": 6331000000,
            "revenue": 383285000000,
            "cost_of_goods_sold": 214137000000,
            "gross_profit": 169148000000,
            "operating_income": 114301000000,
            "ebitda": 130541000000,
            "interest_expense": 3933000000,
            "total_debt": 111088000000,
            "dividends_per_share": 0.96,
            "earnings_growth_rate": 10.5,
            "enterprise_value": 2800000000000,
            "free_cash_flow": 101000000000,
            "shares_outstanding": 15550000000,
        }

    def test_full_analysis_workflow(self, tool, apple_financials):
        result = tool.invoke({
            "ratios": ["all"],
            "financial_data": apple_financials,
        })

        # Should compute all 18 ratios
        assert "Financial Ratio Analysis" in result
        assert "Valuation Ratios" in result
        assert "Profitability Ratios" in result
        assert "Liquidity Ratios" in result
        assert "Leverage Ratios" in result
        assert "Efficiency Ratios" in result

        # Check specific values are reasonable
        assert "P/E" in result
        assert "ROE" in result

    def test_targeted_analysis(self, tool, apple_financials):
        result = tool.invoke({
            "ratios": ["pe_ratio", "current_ratio", "debt_to_equity"],
            "financial_data": apple_financials,
        })

        assert "P/E" in result
        assert "Current Ratio" in result
        assert "Debt-to-Equity" in result
        assert "Computed 3/3" in result

    def test_partial_data_graceful_handling(self, tool):
        result = tool.invoke({
            "ratios": ["pe_ratio", "roe", "current_ratio", "debt_to_equity"],
            "financial_data": {
                "market_price_per_share": 150.0,
                "earnings_per_share": 6.0,
            },
        })

        assert "P/E" in result
        assert "Cannot calculate" in result
        assert "Computed 1/4" in result

    def test_bank_financial_analysis(self, tool):
        """Test with banking-specific financials."""
        bank_data = {
            "net_income": 48334000000,
            "total_assets": 3875000000000,
            "shareholders_equity": 292332000000,
            "total_debt": 750000000000,
            "revenue": 154796000000,
            "interest_expense": 72762000000,
            "operating_income": 63274000000,
        }
        result = tool.invoke({
            "ratios": ["roa", "roe", "debt_to_equity", "interest_coverage", "net_margin"],
            "financial_data": bank_data,
        })

        assert "ROA" in result
        assert "ROE" in result
        assert "Computed 5/5" in result
