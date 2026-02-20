"""Unit tests for FinancialRatioCalculatorTool."""

from __future__ import annotations

import pytest

from langchain_fsi.tools.financial_ratios import (
    FinancialRatioCalculatorTool,
    FinancialRatioInput,
    RatioResult,
    _RATIO_DEFS,
    _safe_div,
)


@pytest.fixture
def tool():
    return FinancialRatioCalculatorTool()


@pytest.fixture
def full_financial_data():
    """Comprehensive financial data for Apple-like company."""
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


# ------------------------------------------------------------------
# Utility tests
# ------------------------------------------------------------------

class TestSafeDiv:
    def test_normal_division(self):
        assert _safe_div(10, 2) == 5.0

    def test_division_by_zero(self):
        assert _safe_div(10, 0) is None

    def test_zero_numerator(self):
        assert _safe_div(0, 5) == 0.0


# ------------------------------------------------------------------
# Input validation tests
# ------------------------------------------------------------------

class TestInputValidation:
    def test_input_schema(self):
        inp = FinancialRatioInput(
            ratios=["pe_ratio"],
            financial_data={"market_price_per_share": 150, "earnings_per_share": 6.0},
        )
        assert "pe_ratio" in inp.ratios

    def test_default_ratios(self):
        inp = FinancialRatioInput(financial_data={"net_income": 100})
        assert inp.ratios == ["all"]


# ------------------------------------------------------------------
# Individual ratio tests
# ------------------------------------------------------------------

class TestPERatio:
    def test_basic_calculation(self, tool):
        result = tool._calculate_ratio("pe_ratio", {
            "market_price_per_share": 150.0,
            "earnings_per_share": 6.0,
        })
        assert result.value == pytest.approx(25.0, rel=0.01)
        assert "P/E" in result.ratio_name

    def test_negative_eps(self, tool):
        result = tool._calculate_ratio("pe_ratio", {
            "market_price_per_share": 150.0,
            "earnings_per_share": -3.0,
        })
        assert result.value == pytest.approx(-50.0, rel=0.01)
        assert "unprofitable" in result.interpretation

    def test_zero_eps(self, tool):
        result = tool._calculate_ratio("pe_ratio", {
            "market_price_per_share": 150.0,
            "earnings_per_share": 0.0,
        })
        assert result.value is None
        assert "division by zero" in result.interpretation


class TestROE:
    def test_basic_calculation(self, tool):
        result = tool._calculate_ratio("roe", {
            "net_income": 25000000,
            "shareholders_equity": 150000000,
        })
        assert result.value == pytest.approx(0.1667, rel=0.01)
        assert "ROE" in result.ratio_name

    def test_negative_roe(self, tool):
        result = tool._calculate_ratio("roe", {
            "net_income": -10000000,
            "shareholders_equity": 150000000,
        })
        assert result.value < 0
        assert "negative" in result.interpretation or "losing" in result.interpretation


class TestCurrentRatio:
    def test_healthy(self, tool):
        result = tool._calculate_ratio("current_ratio", {
            "current_assets": 200000,
            "current_liabilities": 120000,
        })
        assert result.value == pytest.approx(1.6667, rel=0.01)
        assert "healthy" in result.interpretation.lower() or "adequate" in result.interpretation.lower()

    def test_below_one(self, tool):
        result = tool._calculate_ratio("current_ratio", {
            "current_assets": 80000,
            "current_liabilities": 120000,
        })
        assert result.value < 1.0
        assert "concern" in result.interpretation.lower() or "below 1.0" in result.interpretation.lower()


class TestQuickRatio:
    def test_basic(self, tool):
        result = tool._calculate_ratio("quick_ratio", {
            "current_assets": 200000,
            "inventory": 50000,
            "current_liabilities": 120000,
        })
        expected = (200000 - 50000) / 120000
        assert result.value == pytest.approx(expected, rel=0.01)


class TestDebtToEquity:
    def test_with_total_debt(self, tool):
        result = tool._calculate_ratio("debt_to_equity", {
            "total_debt": 100000,
            "shareholders_equity": 200000,
        })
        assert result.value == pytest.approx(0.5, rel=0.01)

    def test_with_total_liabilities_fallback(self, tool):
        result = tool._calculate_ratio("debt_to_equity", {
            "total_liabilities": 150000,
            "shareholders_equity": 200000,
        })
        assert result.value == pytest.approx(0.75, rel=0.01)


class TestInterestCoverage:
    def test_healthy(self, tool):
        result = tool._calculate_ratio("interest_coverage", {
            "operating_income": 50000,
            "interest_expense": 5000,
        })
        assert result.value == pytest.approx(10.0, rel=0.01)
        assert "strong" in result.interpretation.lower() or "comfortable" in result.interpretation.lower()

    def test_dangerous(self, tool):
        result = tool._calculate_ratio("interest_coverage", {
            "operating_income": 6000,
            "interest_expense": 5000,
        })
        assert result.value == pytest.approx(1.2, rel=0.01)
        assert "danger" in result.interpretation.lower() or "struggle" in result.interpretation.lower()


class TestMargins:
    def test_gross_margin(self, tool):
        result = tool._calculate_ratio("gross_margin", {
            "gross_profit": 60000,
            "revenue": 100000,
        })
        assert result.value == pytest.approx(0.6, rel=0.01)
        assert "60.00%" in result.formatted_value

    def test_gross_margin_from_cogs(self, tool):
        result = tool._calculate_ratio("gross_margin", {
            "revenue": 100000,
            "cost_of_goods_sold": 40000,
        })
        assert result.value == pytest.approx(0.6, rel=0.01)

    def test_net_margin(self, tool):
        result = tool._calculate_ratio("net_margin", {
            "net_income": 15000,
            "revenue": 100000,
        })
        assert result.value == pytest.approx(0.15, rel=0.01)
        assert "15.00%" in result.formatted_value


# ------------------------------------------------------------------
# Missing data tests
# ------------------------------------------------------------------

class TestMissingData:
    def test_missing_required_fields(self, tool):
        result = tool._calculate_ratio("pe_ratio", {"market_price_per_share": 150.0})
        assert result.value is None
        assert "earnings_per_share" in result.missing_inputs
        assert "Cannot calculate" in result.interpretation

    def test_unknown_ratio(self, tool):
        result = tool._calculate_ratio("nonexistent_ratio", {})
        assert "Unknown ratio" in result.interpretation


# ------------------------------------------------------------------
# Full calculation tests
# ------------------------------------------------------------------

class TestFullCalculation:
    def test_all_ratios(self, tool, full_financial_data):
        result = tool._run(ratios=["all"], financial_data=full_financial_data)
        assert "Financial Ratio Analysis" in result
        assert "Valuation Ratios" in result
        assert "Profitability Ratios" in result
        assert "Liquidity Ratios" in result
        assert "Leverage Ratios" in result

    def test_specific_ratios(self, tool, full_financial_data):
        result = tool._run(
            ratios=["pe_ratio", "roe", "current_ratio"],
            financial_data=full_financial_data,
        )
        assert "P/E" in result
        assert "ROE" in result
        assert "Current Ratio" in result
        assert "Computed 3/3" in result

    def test_partial_data(self, tool):
        result = tool._run(
            ratios=["pe_ratio", "roe"],
            financial_data={"market_price_per_share": 150, "earnings_per_share": 6.0},
        )
        assert "P/E" in result
        assert "Cannot calculate" in result  # ROE should fail
        assert "Computed 1/2" in result


# ------------------------------------------------------------------
# Format and tool metadata tests
# ------------------------------------------------------------------

class TestToolMetadata:
    def test_tool_name(self, tool):
        assert tool.name == "financial_ratio_calculator"

    def test_tool_description(self, tool):
        assert "financial ratio" in tool.description.lower()

    def test_args_schema(self, tool):
        assert tool.args_schema == FinancialRatioInput

    def test_format_percentage(self):
        formatted = FinancialRatioCalculatorTool._format_value("roe", 0.156)
        assert "15.60%" in formatted

    def test_format_multiple(self):
        formatted = FinancialRatioCalculatorTool._format_value("pe_ratio", 25.3)
        assert "25.30x" in formatted

    def test_format_eps(self):
        formatted = FinancialRatioCalculatorTool._format_value("eps", 6.13)
        assert "$6.13" in formatted


class TestRatioDefinitions:
    def test_all_ratios_have_required_fields(self):
        for key, defn in _RATIO_DEFS.items():
            assert "name" in defn, f"{key} missing name"
            assert "category" in defn, f"{key} missing category"
            assert "required" in defn, f"{key} missing required"
            assert "formula" in defn, f"{key} missing formula"

    def test_categories_are_valid(self):
        valid_cats = {"valuation", "profitability", "liquidity", "leverage", "efficiency"}
        for key, defn in _RATIO_DEFS.items():
            assert defn["category"] in valid_cats, f"{key} has invalid category"
