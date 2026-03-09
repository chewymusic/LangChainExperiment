"""OFAC Sanctions Screening Tool for LangChain.

Wraps the U.S. Treasury OFAC Specially Designated Nationals (SDN) API
for entity screening with fuzzy matching support.

Example:
    .. code-block:: python

        from langchain_fsi import OFACSanctionsScreeningTool

        tool = OFACSanctionsScreeningTool()
        result = tool.invoke({"name": "John Doe", "entity_type": "individual"})
        print(result)
"""

from __future__ import annotations

import difflib
import logging
import re
from typing import Any, Dict, List, Optional, Type

import aiohttp
import requests
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# OFAC SDN API endpoint
OFAC_SDN_API_URL = "https://api.ofac-api.com/v4/search"

# Minimum score for fuzzy match to be considered a potential hit
DEFAULT_MIN_SCORE = 80
DEFAULT_SCORE_THRESHOLD = 95  # Score above which a match is considered "strong"


class OFACScreeningInput(BaseModel):
    """Input schema for OFAC sanctions screening."""

    name: str = Field(description="Full name of the entity or individual to screen.")
    entity_type: str = Field(
        default="individual",
        description="Type of entity: 'individual', 'entity', or 'vessel'.",
    )
    country: str = Field(
        default="",
        description="Optional country filter (ISO 2-letter code or full name).",
    )
    min_score: int = Field(
        default=DEFAULT_MIN_SCORE,
        description="Minimum fuzzy match score (0-100) to include in results.",
    )


class SDNMatch(BaseModel):
    """A single match result from the SDN list."""

    name: str = Field(description="Name as listed on the SDN list.")
    match_score: float = Field(description="Fuzzy match confidence score (0-100).")
    sdn_type: str = Field(default="", description="Type: Individual, Entity, Vessel, Aircraft.")
    program: str = Field(default="", description="Sanctions program (e.g. SDGT, IRAN, UKRAINE).")
    title: str = Field(default="", description="Title if available.")
    remarks: str = Field(default="", description="Additional remarks from the SDN entry.")
    addresses: List[str] = Field(default_factory=list, description="Known addresses.")
    aliases: List[str] = Field(default_factory=list, description="Known aliases.")
    ids: List[str] = Field(default_factory=list, description="Known ID numbers.")
    country: str = Field(default="", description="Country if available.")


class OFACScreeningResult(BaseModel):
    """Complete result of an OFAC screening."""

    query_name: str = Field(description="The name that was screened.")
    query_entity_type: str = Field(description="Entity type queried.")
    total_matches: int = Field(description="Number of potential matches found.")
    strong_matches: int = Field(
        description="Number of matches above the strong match threshold."
    )
    risk_level: str = Field(
        description="Overall risk level: 'HIGH', 'MEDIUM', 'LOW', or 'CLEAR'."
    )
    matches: List[SDNMatch] = Field(default_factory=list, description="Detailed match results.")
    screening_notes: str = Field(
        default="", description="Human-readable summary of screening results."
    )


class OFACSanctionsScreeningTool(BaseTool):
    """LangChain Tool for screening entities against the OFAC SDN list.

    Performs name-based screening against the U.S. Treasury's Office of
    Foreign Assets Control (OFAC) Specially Designated Nationals (SDN)
    list. Supports fuzzy matching with configurable thresholds.

    The tool can operate in two modes:
    1. **API mode** (default): Calls the OFAC sanctions API for real-time screening.
    2. **Local mode**: Uses a locally cached SDN list for offline screening.

    Attributes:
        name: Tool name for LangChain.
        description: Tool description for LLM function calling.
        api_key: Optional API key for the OFAC API service.
        use_local_list: Whether to use a locally cached SDN list.
        sdn_entries: Locally cached SDN entries for offline matching.
        strong_match_threshold: Score threshold for a "strong" match.

    Example:
        .. code-block:: python

            tool = OFACSanctionsScreeningTool()
            result = tool.invoke({
                "name": "Bank of Example",
                "entity_type": "entity",
                "country": "IR",
            })
    """

    name: str = "ofac_sanctions_screening"
    description: str = (
        "Screen an entity or individual name against the U.S. Treasury OFAC "
        "Specially Designated Nationals (SDN) sanctions list. Returns match "
        "results with confidence scores. Use this tool to check if a person, "
        "company, or entity appears on U.S. sanctions lists."
    )
    args_schema: Type[BaseModel] = OFACScreeningInput

    api_key: str = Field(default="", description="API key for OFAC API service.")
    use_local_list: bool = Field(
        default=True,
        description="Use local fuzzy matching instead of external API.",
    )
    sdn_entries: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Locally cached SDN entries for offline matching.",
    )
    strong_match_threshold: int = Field(
        default=DEFAULT_SCORE_THRESHOLD,
        description="Score threshold for a 'strong' match (0-100).",
    )

    # ------------------------------------------------------------------
    # Fuzzy matching engine
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_name(name: str) -> str:
        """Normalize a name for comparison.

        Args:
            name: Raw name string.

        Returns:
            Lowercased, stripped, punctuation-reduced name.
        """
        name = name.lower().strip()
        name = re.sub(r"[^\w\s]", " ", name)
        name = re.sub(r"\s+", " ", name)
        return name

    @classmethod
    def _fuzzy_score(cls, query: str, candidate: str) -> float:
        """Calculate fuzzy match score between two names.

        Uses a combination of SequenceMatcher ratio and token-based matching
        to handle name reordering (e.g. "John Smith" vs "Smith, John").

        Args:
            query: The search query name.
            candidate: The SDN list name to compare against.

        Returns:
            Score from 0 to 100.
        """
        q_norm = cls._normalize_name(query)
        c_norm = cls._normalize_name(candidate)

        # Exact match
        if q_norm == c_norm:
            return 100.0

        # SequenceMatcher ratio
        seq_score = difflib.SequenceMatcher(None, q_norm, c_norm).ratio() * 100

        # Token-based matching (handles name reordering)
        q_tokens = set(q_norm.split())
        c_tokens = set(c_norm.split())
        if q_tokens and c_tokens:
            intersection = q_tokens & c_tokens
            token_score = (
                len(intersection) / max(len(q_tokens), len(c_tokens)) * 100
            )
        else:
            token_score = 0.0

        # Take the higher of the two approaches
        return max(seq_score, token_score)

    def _screen_locally(
        self,
        name: str,
        entity_type: str = "",
        country: str = "",
        min_score: int = DEFAULT_MIN_SCORE,
    ) -> List[SDNMatch]:
        """Screen a name against the locally cached SDN list.

        Args:
            name: Name to screen.
            entity_type: Optional entity type filter.
            country: Optional country filter.
            min_score: Minimum score to include.

        Returns:
            List of SDNMatch objects sorted by score descending.
        """
        matches: List[SDNMatch] = []

        for entry in self.sdn_entries:
            entry_name = entry.get("name", "")
            entry_type = entry.get("sdn_type", "").lower()
            entry_country = entry.get("country", "").lower()

            # Type filter
            if entity_type and entity_type.lower() not in entry_type:
                continue

            # Country filter
            if country and country.lower() not in entry_country:
                continue

            # Score against primary name
            score = self._fuzzy_score(name, entry_name)

            # Also check aliases
            aliases = entry.get("aliases", [])
            for alias in aliases:
                alias_score = self._fuzzy_score(name, alias)
                score = max(score, alias_score)

            if score >= min_score:
                matches.append(
                    SDNMatch(
                        name=entry_name,
                        match_score=round(score, 2),
                        sdn_type=entry.get("sdn_type", ""),
                        program=entry.get("program", ""),
                        title=entry.get("title", ""),
                        remarks=entry.get("remarks", ""),
                        addresses=entry.get("addresses", []),
                        aliases=aliases,
                        ids=entry.get("ids", []),
                        country=entry.get("country", ""),
                    )
                )

        matches.sort(key=lambda m: m.match_score, reverse=True)
        return matches[:20]  # Cap at 20 results

    def _screen_via_api(
        self,
        name: str,
        entity_type: str = "",
        country: str = "",
        min_score: int = DEFAULT_MIN_SCORE,
    ) -> List[SDNMatch]:
        """Screen a name via the OFAC API.

        Args:
            name: Name to screen.
            entity_type: Entity type.
            country: Country filter.
            min_score: Minimum score.

        Returns:
            List of SDNMatch objects.
        """
        payload: Dict[str, Any] = {
            "apiKey": self.api_key,
            "minScore": min_score,
            "source": ["SDN"],
            "cases": [
                {
                    "name": name,
                    "type": entity_type or "individual",
                }
            ],
        }
        if country:
            payload["cases"][0]["country"] = country

        headers = {"Content-Type": "application/json"}
        resp = requests.post(OFAC_SDN_API_URL, json=payload, headers=headers, timeout=30)
        resp.raise_for_status()
        data = resp.json()

        matches: List[SDNMatch] = []
        results = data.get("results", {}).get("cases", [{}])
        if results:
            for hit in results[0].get("matches", []):
                matches.append(
                    SDNMatch(
                        name=hit.get("name", ""),
                        match_score=hit.get("score", 0),
                        sdn_type=hit.get("type", ""),
                        program=hit.get("programs", [""])[0] if hit.get("programs") else "",
                        title=hit.get("title", ""),
                        remarks=hit.get("remarks", ""),
                        addresses=[
                            a.get("address", "") for a in hit.get("addresses", [])
                        ],
                        aliases=[a.get("name", "") for a in hit.get("akas", [])],
                        ids=[
                            f"{i.get('type', '')}: {i.get('number', '')}"
                            for i in hit.get("ids", [])
                        ],
                        country=hit.get("country", ""),
                    )
                )

        return matches

    def _assess_risk(self, matches: List[SDNMatch]) -> str:
        """Determine overall risk level from match results.

        Args:
            matches: List of SDN matches.

        Returns:
            Risk level string: 'HIGH', 'MEDIUM', 'LOW', or 'CLEAR'.
        """
        if not matches:
            return "CLEAR"

        max_score = max(m.match_score for m in matches)
        if max_score >= self.strong_match_threshold:
            return "HIGH"
        elif max_score >= 85:
            return "MEDIUM"
        elif max_score >= DEFAULT_MIN_SCORE:
            return "LOW"
        return "CLEAR"

    def _generate_notes(self, result: OFACScreeningResult) -> str:
        """Generate human-readable screening notes.

        Args:
            result: The screening result.

        Returns:
            Summary text describing the screening outcome.
        """
        if result.risk_level == "CLEAR":
            return (
                f"No potential OFAC SDN matches found for '{result.query_name}'. "
                f"The entity does not appear to be on the SDN list based on "
                f"name-based screening. Note: This does not constitute legal "
                f"clearance — additional due diligence may be required."
            )

        lines = [
            f"OFAC SDN screening for '{result.query_name}' returned "
            f"{result.total_matches} potential match(es).",
        ]

        if result.strong_matches > 0:
            lines.append(
                f"WARNING: {result.strong_matches} strong match(es) found "
                f"(score >= {self.strong_match_threshold})."
            )

        for i, m in enumerate(result.matches[:5], 1):
            lines.append(
                f"\n  Match {i}: {m.name} (Score: {m.match_score}%)"
            )
            if m.program:
                lines.append(f"    Program: {m.program}")
            if m.country:
                lines.append(f"    Country: {m.country}")
            if m.aliases:
                lines.append(f"    Aliases: {', '.join(m.aliases[:3])}")

        lines.append(
            f"\nRisk Level: {result.risk_level}. "
            f"This screening is for informational purposes and does not "
            f"constitute legal compliance advice."
        )
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # LangChain Tool interface
    # ------------------------------------------------------------------

    def _build_result(
        self, name: str, entity_type: str, matches: List[SDNMatch],
    ) -> str:
        """Build the screening result and return notes.

        Args:
            name: Queried name.
            entity_type: Queried entity type.
            matches: List of SDN matches.

        Returns:
            Human-readable screening notes.
        """
        strong_matches = sum(
            1 for m in matches if m.match_score >= self.strong_match_threshold
        )
        risk_level = self._assess_risk(matches)

        result = OFACScreeningResult(
            query_name=name,
            query_entity_type=entity_type,
            total_matches=len(matches),
            strong_matches=strong_matches,
            risk_level=risk_level,
            matches=matches,
        )
        result.screening_notes = self._generate_notes(result)
        return result.screening_notes

    def _run(
        self,
        name: str,
        entity_type: str = "individual",
        country: str = "",
        min_score: int = DEFAULT_MIN_SCORE,
    ) -> str:
        """Run OFAC sanctions screening.

        Args:
            name: Name to screen.
            entity_type: Entity type.
            country: Country filter.
            min_score: Minimum match score.

        Returns:
            Human-readable string with screening results.
        """
        if self.use_local_list or not self.api_key:
            matches = self._screen_locally(name, entity_type, country, min_score)
        else:
            try:
                matches = self._screen_via_api(name, entity_type, country, min_score)
            except requests.RequestException as e:
                logger.warning("API call failed, falling back to local: %s", e)
                matches = self._screen_locally(name, entity_type, country, min_score)

        return self._build_result(name, entity_type, matches)

    async def _arun(
        self,
        name: str,
        entity_type: str = "individual",
        country: str = "",
        min_score: int = DEFAULT_MIN_SCORE,
    ) -> str:
        """Async run OFAC sanctions screening.

        Args:
            name: Name to screen.
            entity_type: Entity type.
            country: Country filter.
            min_score: Minimum match score.

        Returns:
            Human-readable string with screening results.
        """
        if self.use_local_list or not self.api_key:
            matches = self._screen_locally(name, entity_type, country, min_score)
        else:
            try:
                async with aiohttp.ClientSession() as session:
                    payload = {
                        "apiKey": self.api_key,
                        "minScore": min_score,
                        "source": ["SDN"],
                        "cases": [{"name": name, "type": entity_type}],
                    }
                    if country:
                        payload["cases"][0]["country"] = country

                    async with session.post(
                        OFAC_SDN_API_URL,
                        json=payload,
                        timeout=aiohttp.ClientTimeout(total=30),
                    ) as resp:
                        resp.raise_for_status()
                        data = await resp.json()

                    matches = []
                    results = data.get("results", {}).get("cases", [{}])
                    if results:
                        for hit in results[0].get("matches", []):
                            matches.append(
                                SDNMatch(
                                    name=hit.get("name", ""),
                                    match_score=hit.get("score", 0),
                                    sdn_type=hit.get("type", ""),
                                    program=(
                                        hit.get("programs", [""])[0]
                                        if hit.get("programs") else ""
                                    ),
                                    title=hit.get("title", ""),
                                    remarks=hit.get("remarks", ""),
                                    addresses=[
                                        a.get("address", "")
                                        for a in hit.get("addresses", [])
                                    ],
                                    aliases=[
                                        a.get("name", "")
                                        for a in hit.get("akas", [])
                                    ],
                                    ids=[
                                        f"{i.get('type', '')}: {i.get('number', '')}"
                                        for i in hit.get("ids", [])
                                    ],
                                    country=hit.get("country", ""),
                                )
                            )
            except Exception as e:
                logger.warning("Async API call failed, using local: %s", e)
                matches = self._screen_locally(name, entity_type, country, min_score)

        return self._build_result(name, entity_type, matches)
