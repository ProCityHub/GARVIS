"""Tests for non-destructive research-record redirection."""

import unittest

from garvis.research_routing import (
    UNKNOWN_DESTINATION,
    Redirection,
    ResearchRecord,
    RoutingStatus,
    ValidationFamily,
    complete_redirection,
    validate_research_record,
)


class ResearchRoutingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.record = ResearchRecord(
            record_id="research-001",
            payload={"claim": "unresolved discovery", "source": "notebook"},
        )

    def test_failed_discovery_proposes_redirection_without_discarding_record(self) -> None:
        result = validate_research_record(
            self.record,
            ValidationFamily.DISCOVERY,
            passed=False,
            destination="UNKNOWN",
            reason="No matching destination could be established.",
            evidence=("source lookup returned no match",),
        )

        self.assertIs(result.record, self.record)
        self.assertFalse(result.passed)
        self.assertFalse(result.discarded)
        self.assertTrue(result.processing_continues)
        self.assertIsNotNone(result.redirection)
        assert result.redirection is not None
        self.assertEqual(result.redirection.destination, UNKNOWN_DESTINATION)
        self.assertEqual(
            result.redirection.reason,
            "No matching destination could be established.",
        )
        self.assertEqual(result.redirection.evidence, ("source lookup returned no match",))
        self.assertEqual(result.redirection.status, RoutingStatus.PROPOSED)

    def test_proposed_and_completed_redirection_are_distinct(self) -> None:
        proposed = validate_research_record(
            self.record,
            ValidationFamily.DISCOVERY,
            passed=False,
            reason="Destination unresolved.",
            evidence=("directory search was inconclusive",),
        )
        completed = complete_redirection(proposed)

        self.assertIsNotNone(proposed.redirection)
        self.assertIsNotNone(completed.redirection)
        assert proposed.redirection is not None
        assert completed.redirection is not None
        self.assertEqual(proposed.redirection.status, RoutingStatus.PROPOSED)
        self.assertEqual(completed.redirection.status, RoutingStatus.COMPLETED)
        self.assertEqual(completed.redirection.destination, UNKNOWN_DESTINATION)
        self.assertEqual(proposed.redirection.status, RoutingStatus.PROPOSED)
        self.assertIs(completed.record, self.record)

    def test_other_validation_families_are_explicit(self) -> None:
        self.assertEqual(
            {family.value for family in ValidationFamily},
            {"discovery", "definition", "filing", "redirection"},
        )
        for family in (
            ValidationFamily.DEFINITION,
            ValidationFamily.FILING,
            ValidationFamily.REDIRECTION,
        ):
            result = validate_research_record(self.record, family, passed=False)
            self.assertIsNone(result.redirection)
            self.assertIs(result.record, self.record)
            self.assertFalse(result.discarded)
            self.assertTrue(result.processing_continues)

    def test_redirection_requires_reason_and_evidence(self) -> None:
        with self.assertRaises(ValueError):
            Redirection(
                destination=UNKNOWN_DESTINATION,
                reason=" ",
                evidence=("source evidence",),
            )
        with self.assertRaises(ValueError):
            Redirection(
                destination=UNKNOWN_DESTINATION,
                reason="Destination unresolved.",
                evidence=(),
            )


if __name__ == "__main__":
    unittest.main()
