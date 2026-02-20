"""Financial Ratio Calculator Tool for LangChain.

Calculates and explains standard financial ratios from raw financial
data inputs.

Example:
    .. code-block:: python

        from langchain_fsi import FinancialRatioCalculatorTool

        tool = FinancialRatioCalculatorTool()
        result = tool.invoke({
            "ratios": ["pe_ratio", "roe", "current_ratio"],
            "financial_data": {
                "market_price_per_share": 150.0,
                "earnings_per_share": 6.5,
                "net_income": 94680000000,
                "shareholders_equity": 62146000000,
                "current_assets": 135405000000,
                "current_liabilities": 145308000000,
            }
        })
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Type

from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class FinancialRatioInput(BaseModel):
    """Input schema for the financial ratio calculator."""

    ratios: List[str] = Field(
        default_factory=lambda: ["all"],
        description=(
            "List of ratios to calculate. Options: 'pe_ratio', 'pb_ratio', "
            "'roe', 'roa', 'current_ratio', 'quick_ratio', 'debt_to_equity', "
            "'interest_coverage', 'gross_margin', 'operating_margin', "
            "'net_margin', 'asset_turnover', 'inventory_turnover', "
            "'eps', 'dividend_yield', 'peg_ratio', 'ev_to_ebitda', "
            "'free_cash_flow_yield', or 'all' for all calculable ratios."
        ),
    )
    financial_data: Dict[str, float] = Field(
        description=(
            "Dictionary of raw financial data. Keys can include: "
            "'market_price_per_share', 'earnings_per_share', 'book_value_per_share', "
            "'net_income', 'total_assets', 'total_liabilities', 'shareholders_equity', "
            "'current_assets', 'current_liabilities', 'inventory', 'revenue', "
            "'cost_of_goods_sold', 'gross_profit', 'operating_income', 'ebitda', "
            "'interest_expense', 'total_debt', 'dividends_per_share', "
            "'earnings_growth_rate', 'enterprise_value', 'free_cash_flow', "
            "'shares_outstanding', 'prepaid_expenses'."
        ),
    )


class RatioResult(BaseModel):
    """Result for a single financial ratio calculation."""

    ratio_name: str = Field(description="Human-readable name of the ratio.")
    ratio_key: str = Field(description="Machine-readable key for the ratio.")
    value: Optional[float] = Field(default=None, description="Calculated value.")
    formatted_value: str = Field(default="N/A", description="Formatted display value.")
    interpretation: str = Field(
        default="", description="Natural language explanation of what this ratio indicates."
    )
    category: str = Field(
        default="",
        description="Ratio category: 'valuation', 'profitability', 'liquidity', "
        "'leverage', 'efficiency'.",
    )
    inputs_used: Dict[str, float] = Field(
        default_factory=dict, description="Financial data inputs used in calculation."
    )
    missing_inputs: List[str] = Field(
        default_factory=list, description="Required inputs that were missing."
    )


# ------------------------------------------------------------------
# Ratio definitions — each is a (name, category, required_fields, calc_fn, interpret_fn)
# ------------------------------------------------------------------

def _safe_div(numerator: float, denominator: float) -> Optional[float]:
    """Safe division returning None if denominator is zero."""
    if denominator == 0:
        return None
    return numerator / denominator


# Interpretation thresholds and commentary
_RATIO_DEFS: Dict[str, Dict[str, Any]] = {
    "pe_ratio": {
        "name": "Price-to-Earnings (P/E) Ratio",
        "category": "valuation",
        "required": ["market_price_per_share", "earnings_per_share"],
        "formula": "Market Price per Share / Earnings per Share",
    },
    "pb_ratio": {
        "name": "Price-to-Book (P/B) Ratio",
        "category": "valuation",
        "required": ["market_price_per_share", "book_value_per_share"],
        "formula": "Market Price per Share / Book Value per Share",
    },
    "roe": {
        "name": "Return on Equity (ROE)",
        "category": "profitability",
        "required": ["net_income", "shareholders_equity"],
        "formula": "Net Income / Shareholders' Equity",
    },
    "roa": {
        "name": "Return on Assets (ROA)",
        "category": "profitability",
        "required": ["net_income", "total_assets"],
        "formula": "Net Income / Total Assets",
    },
    "current_ratio": {
        "name": "Current Ratio",
        "category": "liquidity",
        "required": ["current_assets", "current_liabilities"],
        "formula": "Current Assets / Current Liabilities",
    },
    "quick_ratio": {
        "name": "Quick Ratio (Acid Test)",
        "category": "liquidity",
        "required": ["current_assets", "inventory", "current_liabilities"],
        "formula": "(Current Assets - Inventory) / Current Liabilities",
    },
    "debt_to_equity": {
        "name": "Debt-to-Equity Ratio",
        "category": "leverage",
        "required": ["total_debt", "shareholders_equity"],
        "formula": "Total Debt / Shareholders' Equity",
        "alt_required": ["total_liabilities", "shareholders_equity"],
    },
    "interest_coverage": {
        "name": "Interest Coverage Ratio",
        "category": "leverage",
        "required": ["operating_income", "interest_expense"],
        "alt_required": ["ebitda", "interest_expense"],
        "formula": "Operating Income (or EBITDA) / Interest Expense",
    },
    "gross_margin": {
        "name": "Gross Profit Margin",
        "category": "profitability",
        "required": ["gross_profit", "revenue"],
        "alt_required": ["revenue", "cost_of_goods_sold"],
        "formula": "Gross Profit / Revenue",
    },
    "operating_margin": {
        "name": "Operating Profit Margin",
        "category": "profitability",
        "required": ["operating_income", "revenue"],
        "formula": "Operating Income / Revenue",
    },
    "net_margin": {
        "name": "Net Profit Margin",
        "category": "profitability",
        "required": ["net_income", "revenue"],
        "formula": "Net Income / Revenue",
    },
    "asset_turnover": {
        "name": "Asset Turnover Ratio",
        "category": "efficiency",
        "required": ["revenue", "total_assets"],
        "formula": "Revenue / Total Assets",
    },
    "inventory_turnover": {
        "name": "Inventory Turnover Ratio",
        "category": "efficiency",
        "required": ["cost_of_goods_sold", "inventory"],
        "formula": "Cost of Goods Sold / Inventory",
    },
    "eps": {
        "name": "Earnings Per Share (EPS)",
        "category": "valuation",
        "required": ["net_income", "shares_outstanding"],
        "formula": "Net Income / Shares Outstanding",
    },
    "dividend_yield": {
        "name": "Dividend Yield",
        "category": "valuation",
        "required": ["dividends_per_share", "market_price_per_share"],
        "formula": "Dividends per Share / Market Price per Share",
    },
    "peg_ratio": {
        "name": "PEG Ratio",
        "category": "valuation",
        "required": ["market_price_per_share", "earnings_per_share", "earnings_growth_rate"],
        "formula": "P/E Ratio / Earnings Growth Rate",
    },
    "ev_to_ebitda": {
        "name": "EV/EBITDA",
        "category": "valuation",
        "required": ["enterprise_value", "ebitda"],
        "formula": "Enterprise Value / EBITDA",
    },
    "free_cash_flow_yield": {
        "name": "Free Cash Flow Yield",
        "category": "valuation",
        "required": ["free_cash_flow", "market_price_per_share", "shares_outstanding"],
        "formula": "Free Cash Flow / Market Capitalization",
    },
}


class FinancialRatioCalculatorTool(BaseTool):
    """Calculate and explain standard financial ratios.

    Takes raw financial data inputs and computes requested ratios along
    with natural language explanations of what the values indicate.

    Supports 18 standard financial ratios across five categories:
    valuation, profitability, liquidity, leverage, and efficiency.

    Attributes:
        name: Tool name.
        description: Tool description for LLM.

    Example:
        .. code-block:: python

            tool = FinancialRatioCalculatorTool()
            result = tool.invoke({
                "ratios": ["current_ratio", "roe"],
                "financial_data": {
                    "current_assets": 100000,
                    "current_liabilities": 60000,
                    "net_income": 25000,
                    "shareholders_equity": 150000,
                }
            })
    """

    name: str = "financial_ratio_calculator"
    description: str = (
        "Calculate and explain financial ratios from raw financial data. "
        "Provide financial data (assets, liabilities, income, etc.) and "
        "specify which ratios to compute. Returns calculated values with "
        "natural language explanations of what they indicate about the "
        "company's financial health."
    )
    args_schema: Type[BaseModel] = FinancialRatioInput

    def _calculate_ratio(
        self, ratio_key: str, data: Dict[str, float]
    ) -> RatioResult:
        """Calculate a single financial ratio.

        Args:
            ratio_key: Key identifying the ratio.
            data: Financial data dictionary.

        Returns:
            RatioResult with calculated value and interpretation.
        """
        defn = _RATIO_DEFS.get(ratio_key)
        if not defn:
            return RatioResult(
                ratio_name=ratio_key,
                ratio_key=ratio_key,
                interpretation=f"Unknown ratio: '{ratio_key}'.",
            )

        required = defn["required"]
        alt_required = defn.get("alt_required", [])

        # Check for required inputs
        missing = [k for k in required if k not in data]
        if missing and alt_required:
            alt_missing = [k for k in alt_required if k not in data]
            if not alt_missing:
                missing = []
                required = alt_required

        inputs_used = {k: data[k] for k in required if k in data}

        if missing:
            return RatioResult(
                ratio_name=defn["name"],
                ratio_key=ratio_key,
                category=defn["category"],
                inputs_used=inputs_used,
                missing_inputs=missing,
                interpretation=(
                    f"Cannot calculate {defn['name']}: missing "
                    f"{', '.join(missing)}. Formula: {defn['formula']}."
                ),
            )

        # Calculate
        value = self._compute(ratio_key, data, required)
        if value is None:
            return RatioResult(
                ratio_name=defn["name"],
                ratio_key=ratio_key,
                category=defn["category"],
                inputs_used=inputs_used,
                interpretation=f"Cannot calculate {defn['name']}: division by zero.",
            )

        formatted = self._format_value(ratio_key, value)
        interpretation = self._interpret(ratio_key, value, defn)

        return RatioResult(
            ratio_name=defn["name"],
            ratio_key=ratio_key,
            value=round(value, 4),
            formatted_value=formatted,
            interpretation=interpretation,
            category=defn["category"],
            inputs_used=inputs_used,
        )

    @staticmethod
    def _compute(
        ratio_key: str, data: Dict[str, float], required: List[str]
    ) -> Optional[float]:
        """Execute the ratio calculation.

        Args:
            ratio_key: Ratio identifier.
            data: Financial data.
            required: Required field names.

        Returns:
            Calculated value or None.
        """
        d = data

        if ratio_key == "pe_ratio":
            return _safe_div(d["market_price_per_share"], d["earnings_per_share"])
        elif ratio_key == "pb_ratio":
            return _safe_div(d["market_price_per_share"], d["book_value_per_share"])
        elif ratio_key == "roe":
            return _safe_div(d["net_income"], d["shareholders_equity"])
        elif ratio_key == "roa":
            return _safe_div(d["net_income"], d["total_assets"])
        elif ratio_key == "current_ratio":
            return _safe_div(d["current_assets"], d["current_liabilities"])
        elif ratio_key == "quick_ratio":
            return _safe_div(
                d["current_assets"] - d.get("inventory", 0), d["current_liabilities"]
            )
        elif ratio_key == "debt_to_equity":
            debt = d.get("total_debt", d.get("total_liabilities", 0))
            return _safe_div(debt, d["shareholders_equity"])
        elif ratio_key == "interest_coverage":
            income = d.get("operating_income", d.get("ebitda", 0))
            return _safe_div(income, d["interest_expense"])
        elif ratio_key == "gross_margin":
            gp = d.get("gross_profit")
            if gp is None:
                gp = d["revenue"] - d.get("cost_of_goods_sold", 0)
            return _safe_div(gp, d["revenue"])
        elif ratio_key == "operating_margin":
            return _safe_div(d["operating_income"], d["revenue"])
        elif ratio_key == "net_margin":
            return _safe_div(d["net_income"], d["revenue"])
        elif ratio_key == "asset_turnover":
            return _safe_div(d["revenue"], d["total_assets"])
        elif ratio_key == "inventory_turnover":
            return _safe_div(d["cost_of_goods_sold"], d["inventory"])
        elif ratio_key == "eps":
            return _safe_div(d["net_income"], d["shares_outstanding"])
        elif ratio_key == "dividend_yield":
            return _safe_div(d["dividends_per_share"], d["market_price_per_share"])
        elif ratio_key == "peg_ratio":
            pe = _safe_div(d["market_price_per_share"], d["earnings_per_share"])
            if pe is None:
                return None
            return _safe_div(pe, d["earnings_growth_rate"])
        elif ratio_key == "ev_to_ebitda":
            return _safe_div(d["enterprise_value"], d["ebitda"])
        elif ratio_key == "free_cash_flow_yield":
            market_cap = d["market_price_per_share"] * d["shares_outstanding"]
            return _safe_div(d["free_cash_flow"], market_cap)

        return None

    @staticmethod
    def _format_value(ratio_key: str, value: float) -> str:
        """Format a ratio value for display.

        Args:
            ratio_key: Ratio identifier.
            value: Calculated value.

        Returns:
            Human-readable formatted string.
        """
        pct_ratios = {
            "roe", "roa", "gross_margin", "operating_margin", "net_margin",
            "dividend_yield", "free_cash_flow_yield",
        }
        if ratio_key in pct_ratios:
            return f"{value * 100:.2f}%"
        elif ratio_key == "eps":
            return f"${value:.2f}"
        else:
            return f"{value:.2f}x"

    @staticmethod
    def _interpret(ratio_key: str, value: float, defn: Dict[str, Any]) -> str:
        """Generate a natural language interpretation.

        Args:
            ratio_key: Ratio identifier.
            value: Calculated value.
            defn: Ratio definition dict.

        Returns:
            Interpretation text.
        """
        name = defn["name"]

        interpretations: Dict[str, str] = {}

        if ratio_key == "pe_ratio":
            if value < 0:
                detail = "negative, indicating the company is currently unprofitable"
            elif value < 15:
                detail = "relatively low, suggesting the stock may be undervalued or the company is in a mature/slow-growth industry"
            elif value <= 25:
                detail = "moderate, typical for established companies with steady growth"
            else:
                detail = "relatively high, suggesting investors expect significant future earnings growth"
            return f"The {name} is {value:.2f}x — {detail}. The S&P 500 historical average is ~15-20x."

        if ratio_key == "pb_ratio":
            if value < 1:
                detail = "below book value, which may indicate undervaluation or underlying asset concerns"
            elif value <= 3:
                detail = "moderate, typical for established companies"
            else:
                detail = "high, often seen in asset-light technology or high-growth companies"
            return f"The {name} is {value:.2f}x — {detail}."

        if ratio_key == "roe":
            pct = value * 100
            if pct < 0:
                detail = "negative, meaning the company is losing money relative to equity"
            elif pct < 10:
                detail = "below average, indicating relatively weak returns on equity"
            elif pct <= 20:
                detail = "healthy, indicating efficient use of shareholder capital"
            else:
                detail = "strong, suggesting excellent profitability relative to equity"
            return f"The {name} is {pct:.2f}% — {detail}. A good ROE is typically 15-20%+."

        if ratio_key == "roa":
            pct = value * 100
            if pct < 2:
                detail = "low, which may be normal for capital-intensive industries (banking, utilities)"
            elif pct <= 6:
                detail = "moderate, indicating reasonable asset utilization"
            else:
                detail = "strong, indicating very efficient use of assets to generate profit"
            return f"The {name} is {pct:.2f}% — {detail}."

        if ratio_key == "current_ratio":
            if value < 1:
                detail = "below 1.0, indicating potential liquidity concerns — current liabilities exceed current assets"
            elif value <= 2:
                detail = "healthy, suggesting adequate short-term liquidity"
            else:
                detail = "high, indicating strong liquidity but potentially underutilized assets"
            return f"The {name} is {value:.2f}x — {detail}. Generally, 1.5-2.0x is considered healthy."

        if ratio_key == "quick_ratio":
            if value < 0.5:
                detail = "low, suggesting the company may struggle to meet short-term obligations without selling inventory"
            elif value < 1:
                detail = "moderate, adequate if inventory is easily liquidated"
            else:
                detail = "strong, indicating the company can cover short-term liabilities without inventory sales"
            return f"The {name} is {value:.2f}x — {detail}. Generally, 1.0x+ is considered healthy."

        if ratio_key == "debt_to_equity":
            if value < 0.5:
                detail = "low leverage, indicating conservative financing"
            elif value <= 1.5:
                detail = "moderate leverage, typical for many industries"
            else:
                detail = "high leverage, which increases financial risk but can amplify returns"
            return f"The {name} is {value:.2f}x — {detail}."

        if ratio_key == "interest_coverage":
            if value < 1.5:
                detail = "dangerously low — the company may struggle to service its debt"
            elif value < 3:
                detail = "low, suggesting limited margin for safety on debt payments"
            elif value <= 8:
                detail = "healthy, indicating comfortable debt service capability"
            else:
                detail = "strong, indicating very comfortable debt service capability"
            return f"The {name} is {value:.2f}x — {detail}. Lenders typically prefer 3x+."

        if ratio_key in ("gross_margin", "operating_margin", "net_margin"):
            pct = value * 100
            margin_type = name.replace(" Margin", "").lower()
            if pct < 0:
                detail = "negative, indicating the company is not profitable at this level"
            elif pct < 10:
                detail = "thin, typical for high-volume, low-margin businesses"
            elif pct <= 30:
                detail = "moderate, indicating reasonable profitability"
            else:
                detail = "strong, suggesting pricing power or operational efficiency"
            return f"The {name} is {pct:.2f}% — {detail}."

        if ratio_key == "asset_turnover":
            if value < 0.5:
                detail = "low, typical for capital-intensive industries"
            elif value <= 1.5:
                detail = "moderate, suggesting reasonable efficiency"
            else:
                detail = "high, indicating efficient use of assets to generate revenue"
            return f"The {name} is {value:.2f}x — {detail}."

        if ratio_key == "inventory_turnover":
            if value < 4:
                detail = "low, suggesting slow-moving inventory or potential overstock"
            elif value <= 10:
                detail = "moderate, indicating healthy inventory management"
            else:
                detail = "high, indicating fast-moving inventory or strong demand"
            return f"The {name} is {value:.2f}x — {detail}."

        # Default
        return f"The {name} is {value:.4f}. Formula: {defn['formula']}."

    def _run(
        self,
        ratios: Optional[List[str]] = None,
        financial_data: Optional[Dict[str, float]] = None,
        **kwargs: Any,
    ) -> str:
        """Calculate financial ratios.

        Args:
            ratios: List of ratio keys to calculate, or ["all"].
            financial_data: Raw financial data.

        Returns:
            Formatted string with ratio results and interpretations.
        """
        if financial_data is None:
            financial_data = {}
        if ratios is None or "all" in ratios:
            ratios = list(_RATIO_DEFS.keys())

        results: List[RatioResult] = []
        for key in ratios:
            result = self._calculate_ratio(key, financial_data)
            results.append(result)

        return self._format_output(results)

    async def _arun(
        self,
        ratios: Optional[List[str]] = None,
        financial_data: Optional[Dict[str, float]] = None,
        **kwargs: Any,
    ) -> str:
        """Async calculate financial ratios (delegates to sync).

        Args:
            ratios: Ratio keys.
            financial_data: Financial data.

        Returns:
            Formatted results.
        """
        return self._run(ratios=ratios, financial_data=financial_data)

    @staticmethod
    def _format_output(results: List[RatioResult]) -> str:
        """Format all ratio results into readable output.

        Args:
            results: List of RatioResult objects.

        Returns:
            Formatted multi-line string.
        """
        lines = ["=== Financial Ratio Analysis ===\n"]

        # Group by category
        categories: Dict[str, List[RatioResult]] = {}
        for r in results:
            cat = r.category or "other"
            categories.setdefault(cat, []).append(r)

        cat_order = ["valuation", "profitability", "liquidity", "leverage", "efficiency", "other"]
        cat_labels = {
            "valuation": "Valuation Ratios",
            "profitability": "Profitability Ratios",
            "liquidity": "Liquidity Ratios",
            "leverage": "Leverage Ratios",
            "efficiency": "Efficiency Ratios",
            "other": "Other Ratios",
        }

        for cat in cat_order:
            if cat not in categories:
                continue
            lines.append(f"\n--- {cat_labels.get(cat, cat)} ---")
            for r in categories[cat]:
                lines.append(f"\n{r.ratio_name}: {r.formatted_value}")
                lines.append(f"  {r.interpretation}")
                if r.missing_inputs:
                    lines.append(f"  (Missing: {', '.join(r.missing_inputs)})")

        computed = sum(1 for r in results if r.value is not None)
        lines.append(f"\n\nComputed {computed}/{len(results)} requested ratios.")

        return "\n".join(lines)
