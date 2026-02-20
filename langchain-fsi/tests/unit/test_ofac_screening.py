"""Unit tests for OFACSanctionsScreeningTool."""

from __future__ import annotations

import pytest

from langchain_fsi.tools.ofac_screening import (
    OFACSanctionsScreeningTool,
    OFACScreeningInput,
    OFACScreeningResult,
    SDNMatch,
)


# ------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------

SAMPLE_SDN_ENTRIES = [
    {
        "name": "BANCO DELTA ASIA",
        "sdn_type": "Entity",
        "program": "NPWMD",
        "country": "Macau",
        "aliases": ["BDA", "Delta Asia Financial Group"],
        "addresses": ["Macau"],
        "ids": [],
        "title": "",
        "remarks": "Linked to North Korea financial networks.",
    },
    {
        "name": "IVAN PETROV",
        "sdn_type": "Individual",
        "program": "UKRAINE-EO13661",
        "country": "Russia",
        "aliases": ["Ivan Petrovich Petrov"],
        "addresses": ["Moscow, Russia"],
        "ids": ["Passport: 1234567"],
        "title": "Director",
        "remarks": "Subject to Ukraine-related sanctions.",
    },
    {
        "name": "AL-QAIDA",
        "sdn_type": "Entity",
        "program": "SDGT",
        "country": "",
        "aliases": ["Al Qaeda", "The Base"],
        "addresses": [],
        "ids": [],
        "title": "",
        "remarks": "Designated terrorist organization.",
    },
    {
        "name": "JOHN SMITH",
        "sdn_type": "Individual",
        "program": "SDNTK",
        "country": "Iran",
        "aliases": [],
        "addresses": ["Tehran, Iran"],
        "ids": [],
        "title": "",
        "remarks": "",
    },
]


@pytest.fixture
def tool():
    return OFACSanctionsScreeningTool(
        sdn_entries=SAMPLE_SDN_ENTRIES,
        use_local_list=True,
    )


# ------------------------------------------------------------------
# Input validation tests
# ------------------------------------------------------------------

class TestInputValidation:
    def test_input_schema(self):
        inp = OFACScreeningInput(name="Test Person")
        assert inp.name == "Test Person"
        assert inp.entity_type == "individual"
        assert inp.min_score == 80

    def test_input_with_all_fields(self):
        inp = OFACScreeningInput(
            name="Test Corp",
            entity_type="entity",
            country="US",
            address="123 Main St",
            id_number="EIN-123456",
            min_score=90,
        )
        assert inp.entity_type == "entity"
        assert inp.min_score == 90


# ------------------------------------------------------------------
# Fuzzy matching tests
# ------------------------------------------------------------------

class TestFuzzyMatching:
    def test_exact_match_score_100(self):
        score = OFACSanctionsScreeningTool._fuzzy_score(
            "IVAN PETROV", "IVAN PETROV"
        )
        assert score == 100.0

    def test_case_insensitive_match(self):
        score = OFACSanctionsScreeningTool._fuzzy_score(
            "ivan petrov", "IVAN PETROV"
        )
        assert score == 100.0

    def test_partial_match(self):
        score = OFACSanctionsScreeningTool._fuzzy_score(
            "Ivan", "IVAN PETROV"
        )
        assert score > 40

    def test_no_match(self):
        score = OFACSanctionsScreeningTool._fuzzy_score(
            "Completely Different", "IVAN PETROV"
        )
        assert score < 50

    def test_reordered_name(self):
        score = OFACSanctionsScreeningTool._fuzzy_score(
            "Petrov Ivan", "IVAN PETROV"
        )
        assert score >= 80

    def test_normalize_name(self):
        result = OFACSanctionsScreeningTool._normalize_name("  John  O'Brien-Smith  ")
        assert result == "john o brien smith"


# ------------------------------------------------------------------
# Screening tests
# ------------------------------------------------------------------

class TestLocalScreening:
    def test_exact_match(self, tool):
        matches = tool._screen_locally("IVAN PETROV", "individual")
        assert len(matches) > 0
        assert matches[0].match_score == 100.0
        assert matches[0].name == "IVAN PETROV"

    def test_fuzzy_match(self, tool):
        matches = tool._screen_locally("Ivan Petrof", "individual")
        assert len(matches) > 0
        assert matches[0].match_score > 70

    def test_entity_type_filter(self, tool):
        matches = tool._screen_locally("BANCO DELTA ASIA", "individual")
        assert len(matches) == 0  # Should not match — it's an entity

    def test_country_filter(self, tool):
        matches = tool._screen_locally("IVAN PETROV", "individual", country="Russia")
        assert len(matches) > 0
        matches_iran = tool._screen_locally("IVAN PETROV", "individual", country="Iran")
        assert len(matches_iran) == 0

    def test_alias_matching(self, tool):
        matches = tool._screen_locally("Al Qaeda", "entity")
        assert len(matches) > 0
        assert matches[0].name == "AL-QAIDA"

    def test_no_match(self, tool):
        matches = tool._screen_locally("Jane Doe Regular Person", min_score=95)
        assert len(matches) == 0

    def test_min_score_filtering(self, tool):
        matches_low = tool._screen_locally("Ivan", min_score=30)
        matches_high = tool._screen_locally("Ivan", min_score=95)
        assert len(matches_low) >= len(matches_high)


# ------------------------------------------------------------------
# Risk assessment tests
# ------------------------------------------------------------------

class TestRiskAssessment:
    def test_clear_risk(self, tool):
        result = tool._assess_risk([])
        assert result == "CLEAR"

    def test_high_risk(self, tool):
        matches = [SDNMatch(name="Test", match_score=98.0)]
        result = tool._assess_risk(matches)
        assert result == "HIGH"

    def test_medium_risk(self, tool):
        matches = [SDNMatch(name="Test", match_score=90.0)]
        result = tool._assess_risk(matches)
        assert result == "MEDIUM"

    def test_low_risk(self, tool):
        matches = [SDNMatch(name="Test", match_score=82.0)]
        result = tool._assess_risk(matches)
        assert result == "LOW"


# ------------------------------------------------------------------
# Tool invocation tests
# ------------------------------------------------------------------

class TestToolInvocation:
    def test_run_clear(self, tool):
        result = tool._run(name="Regular Person Nobody")
        assert "CLEAR" in result or "No potential OFAC" in result

    def test_run_with_match(self, tool):
        result = tool._run(name="IVAN PETROV", entity_type="individual")
        assert "IVAN PETROV" in result
        assert "match" in result.lower()

    def test_run_entity_screening(self, tool):
        result = tool._run(name="BANCO DELTA ASIA", entity_type="entity")
        assert "BANCO DELTA ASIA" in result

    def test_tool_metadata(self, tool):
        assert tool.name == "ofac_sanctions_screening"
        assert "SDN" in tool.description
        assert tool.args_schema == OFACScreeningInput

    def test_notes_generation_clear(self, tool):
        result = OFACScreeningResult(
            query_name="Test Person",
            query_entity_type="individual",
            total_matches=0,
            strong_matches=0,
            risk_level="CLEAR",
        )
        notes = tool._generate_notes(result)
        assert "No potential OFAC SDN matches" in notes
        assert "Test Person" in notes

    def test_notes_generation_with_matches(self, tool):
        result = OFACScreeningResult(
            query_name="Suspect Entity",
            query_entity_type="entity",
            total_matches=2,
            strong_matches=1,
            risk_level="HIGH",
            matches=[
                SDNMatch(
                    name="SUSPECT ENTITY",
                    match_score=98.5,
                    program="SDGT",
                    country="IR",
                ),
            ],
        )
        notes = tool._generate_notes(result)
        assert "WARNING" in notes
        assert "strong match" in notes
        assert "HIGH" in notes
