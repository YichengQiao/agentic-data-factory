"""Reviewed independent read groups in three original V3 office fixtures.

Purely local synthetic read arguments are derived from the first *observed*
request record. No other tool, policy-document lookup, or side effect belongs
in this whitelist. Shared by reference packing and optional training reward.
"""
from __future__ import annotations

ELIGIBLE = frozenset({"office_calendar", "office_budget", "office_dependency"})
FIRST = {"office_calendar": "get_meeting_request", "office_budget": "get_mock_budget_case",
         "office_dependency": "get_mock_project_request"}
MAX_PARALLEL_WIDTH = 4  # native reference completion fits the current 256-token rollout budget


def independent_tail(family: str, first_observation: dict) -> list[tuple[str, dict]]:
    """Every argument in the proposed batch comes from one already-seen read."""
    if first_observation.get("ok") is not True:
        raise ValueError("first observation must be successful")
    if family == "office_calendar":
        people = first_observation["participant_ids"]
        if not isinstance(people, list) or not 2 <= len(people) <= 4 or len(set(people)) != len(people):
            raise ValueError("unexpected calendar request participants")
        return [("get_person_calendar", {"person_id": person, "date": first_observation["date"]})
                for person in people] + [("get_room_calendar", {"room_id": first_observation["room_id"],
                                                                "date": first_observation["date"]})]
    if family == "office_budget":
        return [("list_mock_expense_items", {"case_id": first_observation["case_id"]}),
                ("get_mock_conversion_rates", {"date": first_observation["date"]})]
    if family == "office_dependency":
        return [("list_mock_project_tasks", {"project_id": first_observation["project_id"]}),
                ("list_mock_task_dependencies", {"project_id": first_observation["project_id"]})]
    raise ValueError("not a proven independent-read family")
