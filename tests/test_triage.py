"""The world, the checks and the roads. A scripted night watch plays the model."""

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from triage.agent import Diagnosis, Next, build, handle, labels, problem_of
from triage.baselines import last_change
from triage.world import CALLS, CAUSES, RUNBOOK, exam, make

ALL = exam("dev") + exam("test")


def by_id(name):
    return next(i for i in exam("dev") if i.id == name)


class Watch:
    """Knows the truth: walks from the alarm to the broken service. diagnoses: answers to give first."""

    def __init__(self, incident, *diagnoses):
        self.incident, self.first, self.seen = incident, list(diagnoses), []

    def with_structured_output(self, schema, include_raw):
        outer, truth = self, self.incident

        class Form:
            def invoke(self, messages):
                text = messages[-1][1]
                outer.seen.append(text)
                if schema is Next:
                    done = f"[M-{truth.service}-1]" in text
                    parsed = Next(why="", service="done" if done else truth.service)
                elif outer.first:
                    parsed = outer.first.pop(0)
                else:
                    log = next(
                        k
                        for k, v in truth.look(truth.service).items()
                        if k.startswith("L-") and int(v.split()[0]) >= 300
                    )
                    parsed = Diagnosis(service=truth.service, cause=truth.cause, evidence=[log], summary="")
                return {"parsed": parsed, "raw": AIMessage("")}

        return Form()


@pytest.mark.parametrize("incident", ALL, ids=lambda i: i.id)
def test_the_right_diagnosis_fits_the_facts_and_heals(incident):
    out = handle(incident, Watch(incident))
    assert out["problem"] == ""
    if incident.cause == "false alarm":
        assert out["status"] == "no action" and incident.actions == []
    else:
        assert out["status"] == "solved" and len(incident.actions) == 1


@pytest.mark.parametrize("cause", [c for c in CAUSES if c != "false alarm"])
def test_only_the_right_action_heals(cause):
    for action in {a for a, _ in RUNBOOK.values()}:
        for service in CALLS:
            incident = make(cause, 7)
            right = (action, service) == (RUNBOOK[cause][0], incident.service)
            assert incident.act(action, service) is right


def test_most_wrong_diagnoses_are_caught_by_the_facts():
    """The check cannot know the truth. It has to catch what contradicts the metrics, logs and changes."""
    caught = total = 0
    for incident in ALL:
        seen = {s: incident.look(s) for s in CALLS}
        for cause in CAUSES:
            if cause != incident.cause:
                d = {"service": incident.service, "cause": cause, "evidence": [f"M-{incident.service}-1"]}
                caught, total = caught + bool(problem_of(d, seen)), total + 1
    assert caught / total > 0.9


def test_an_answer_that_contradicts_the_facts_goes_back_with_the_reason():
    incident = by_id("disk-full-100")
    wrong = Diagnosis(service=incident.service, cause="memory leak", evidence=[f"M-{incident.service}-5"], summary="")
    watch = Watch(incident, wrong)
    out = handle(incident, watch)
    assert out["status"] == "solved" and len(incident.actions) == 1
    assert "rejected" in watch.seen[-1] and "memory leak" in watch.seen[-1]


def test_invented_evidence_calls_a_person_and_touches_nothing():
    incident = by_id("disk-full-100")
    lie = Diagnosis(service=incident.service, cause="disk full", evidence=["L-nowhere-9"], summary="")
    out = handle(incident, Watch(incident, lie, lie, lie))
    assert out["status"] == "person called" and incident.actions == []


def test_a_trail_that_was_left_too_early_is_followed_to_its_end():
    incident = by_id("slow-query-100")
    first = incident.alert["service"]
    early = Diagnosis(service=first, cause="slow query", evidence=[f"[M-{first}-1] errors: many"], summary="")

    class Hasty(Watch):
        def with_structured_output(self, schema, include_raw):
            form = super().with_structured_output(schema, include_raw)
            if schema is not Next:
                return form
            return type(
                "Done", (), {"invoke": lambda _, m: {"parsed": Next(why="", service="done"), "raw": AIMessage("")}}
            )()

    out = handle(incident, Hasty(incident, early, early))
    assert out["status"] == "solved" and len(incident.actions) == 1
    assert incident.service in out["seen"]


def test_whole_lines_as_evidence_are_cut_down_to_their_labels():
    assert labels(["[M-web-1] errors: 0.7%", "L-card-gateway-2", "L-card-gateway-2"]) == ["M-web-1", "L-card-gateway-2"]


def test_without_the_guard_the_wrong_action_happens():
    incident = by_id("disk-full-100")
    wrong = Diagnosis(service=incident.service, cause="memory leak", evidence=[], summary="")
    handle(incident, Watch(incident, wrong), guard=False)
    assert incident.actions[0][0] == "restart"


def test_nothing_happens_before_a_person_says_yes():
    for answer in (False, "yes", True):
        incident = by_id("bad-deploy-100")
        graph = build(Watch(incident), incident, ask_person=True, saver=InMemorySaver())
        thread = {"configurable": {"thread_id": "1"}}
        waiting = graph.invoke({"seen": {}}, thread)
        assert waiting["__interrupt__"][0].value["evidence"] and incident.actions == []
        out = graph.invoke(Command(resume=answer), thread)
        assert out["status"] == ("solved" if answer is True else "declined")
        assert len(incident.actions) == (answer is True)


def test_the_alarm_often_comes_from_another_service():
    real = [i for i in exam("test") if i.cause != "false alarm"]
    assert sum(i.alert["service"] != i.service for i in real) >= 15


def test_undoing_the_last_change_is_a_real_baseline():
    results = [last_change(i)["status"] for i in exam("test")]
    assert results.count("solved") >= 3
