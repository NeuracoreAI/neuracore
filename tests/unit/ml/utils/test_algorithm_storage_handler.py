"""Tests for AlgorithmStorageHandler's handling of unused parameters."""

from unittest.mock import MagicMock

import pytest

from neuracore.ml.utils import algorithm_storage_handler as handler_module
from neuracore.ml.utils.algorithm_storage_handler import (
    MAX_STORED_UNUSED_PARAMETER_NAMES,
    AlgorithmStorageHandler,
)
from neuracore.ml.utils.validate import AlgorithmCheck

PASSING_STEPS = {
    name: True
    for name, field in AlgorithmCheck.model_fields.items()
    if field.annotation is bool
}


@pytest.fixture
def session(monkeypatch):
    """A fake HTTP session that returns the algorithm record it is given."""
    fake_session = MagicMock()
    fake_session.get.return_value.status_code = 200
    fake_session.get.return_value.json.return_value = {"id": "algorithm-id"}
    fake_session.put.return_value.status_code = 200
    monkeypatch.setattr(
        handler_module, "thread_local_session", lambda **_: fake_session
    )
    monkeypatch.setattr(handler_module, "get_current_org", lambda: "org-id")
    monkeypatch.setattr(handler_module, "get_auth", MagicMock())
    return fake_session


def make_handler(session, algorithm_record: dict) -> AlgorithmStorageHandler:
    session.get.return_value.json.return_value = algorithm_record
    return AlgorithmStorageHandler(algorithm_id="algorithm-id")


@pytest.mark.parametrize(
    "algorithm_record,expected",
    [
        ({"unused_parameter_names": []}, False),
        ({"unused_parameter_names": ["head.weight"]}, True),
        ({"unused_parameter_names": None}, True),
        ({}, True),
    ],
    ids=["all-used", "some-unused", "unknown", "validated-before-field-existed"],
)
def test_may_have_unused_parameters(session, algorithm_record, expected):
    handler = make_handler(session, algorithm_record)

    assert handler.may_have_unused_parameters() is expected


def test_handler_without_algorithm_id_fetches_nothing(session):
    handler = AlgorithmStorageHandler()

    session.get.assert_not_called()
    assert handler.algorithm_metadata == {}


def sent_payload(session) -> dict:
    return session.put.call_args.kwargs["json"]


def test_unused_parameter_names_are_sent_outside_the_checklist(session):
    handler = make_handler(session, {})

    handler.save_algorithm_validation_check(
        checklist=AlgorithmCheck(
            **PASSING_STEPS, unused_parameter_names=["head.weight", "head.bias"]
        ),
        error_message="",
    )

    payload = sent_payload(session)
    assert payload["unused_parameter_names"] == ["head.weight", "head.bias"]
    assert "unused_parameter_names" not in payload["validation_checklist"]
    assert payload["validation_status"] == "available"


def test_unused_parameters_do_not_fail_validation(session):
    handler = make_handler(session, {})

    handler.save_algorithm_validation_check(
        checklist=AlgorithmCheck(**PASSING_STEPS, unused_parameter_names=["x"]),
        error_message="",
    )

    assert sent_payload(session)["validation_status"] == "available"


def test_failed_step_still_fails_validation(session):
    handler = make_handler(session, {})

    handler.save_algorithm_validation_check(
        checklist=AlgorithmCheck(
            **{**PASSING_STEPS, "successfully_backward_pass": False},
            unused_parameter_names=[],
        ),
        error_message="backward failed",
    )

    payload = sent_payload(session)
    assert payload["validation_status"] == "validation_failed"
    assert payload["validation_message"] == "backward failed"


def test_unknown_unused_parameters_are_sent_as_none(session):
    handler = make_handler(session, {})

    handler.save_algorithm_validation_check(
        checklist=AlgorithmCheck(), error_message="failed to load"
    )

    assert sent_payload(session)["unused_parameter_names"] is None


def test_stored_unused_parameter_names_are_capped(session):
    handler = make_handler(session, {})
    names = [f"layer_{index}.weight" for index in range(1000)]

    handler.save_algorithm_validation_check(
        checklist=AlgorithmCheck(**PASSING_STEPS, unused_parameter_names=names),
        error_message="",
    )

    stored = sent_payload(session)["unused_parameter_names"]
    assert stored == names[:MAX_STORED_UNUSED_PARAMETER_NAMES]
    # Training only checks whether the list is empty, so a capped list keeps
    # the same decision.
    assert stored
