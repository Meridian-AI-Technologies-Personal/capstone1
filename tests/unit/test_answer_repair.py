"""The answer checks: what the model says is missing, times and paths, and the one repair attempt."""

import pytest

from app.llm.port import LLMError, LLMReply
from app.rag.answerer import GroundedAnswerer, verify
from test_answerer import hit

HOURS = "Core hours are 10:30 to 16:30 IST.\nThe shared folder is \\\\files.meridian.example.com\\shared (see `smb://files.meridian.example.com/shared`)."


def reply(answer, quote="Core hours are 10:30 to 16:30 IST.", missing="nothing", supported=True):
    return {
        "missing": missing,
        "supported": supported,
        "answer": answer,
        "evidence": [{"source": 1, "quote": quote}],
    }


def check(data, question="what are the core hours"):
    return verify(data, question, [hit(HOURS)])


# ------------------------------------------------------------------------------------- missing


def test_a_gap_the_model_reports_means_no_answer():
    result = check(reply("Core hours are 10:30 to 16:30.", missing="how to apply for the change"))
    assert result.grounded is False and "do not state" in result.reason


@pytest.mark.parametrize("missing", ["nothing", "Nothing.", " none ", "N/A", ""])
def test_nothing_missing_is_accepted_in_any_spelling(missing):
    assert check(reply("Core hours are 10:30 to 16:30.", missing=missing)).grounded is True


def test_a_reply_without_the_field_is_still_checked_as_before():
    data = reply("Core hours are 10:30 to 16:30.")
    del data["missing"]
    assert check(data).grounded is True


# ---------------------------------------------------------------------------- times and paths


def test_the_same_time_written_in_twelve_hour_form_is_allowed():
    assert check(reply("Core hours run until 4:30.")).grounded is True


def test_other_numbers_and_converted_times_that_do_not_match_are_still_rejected():
    result = check(reply("Core hours run until 5:30."))
    assert result.grounded is None and "5:30" in result.reason and result.repairable
    assert check(reply("Core hours are 10:30 to 16:30, about 6 hours.")).grounded is None


def test_a_folder_path_and_a_link_in_backticks_match_the_source():
    answer = r"Open \\files.meridian.example.com\shared, or on a Mac use smb://files.meridian.example.com/shared."
    assert check(reply(answer)).grounded is True


def test_an_invented_path_is_rejected():
    assert check(reply(r"Open \\files.meridian.example.com\finance.")).grounded is None


# ------------------------------------------------------------------------------------ repair


class Scripted:
    def __init__(self, *results):
        self.results, self.requests = list(results), []

    def complete_json(self, system, user, name, schema):
        self.requests.append((name, user))
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return LLMReply(result, "fake")


def ask(llm):
    return GroundedAnswerer(llm).answer("what are the core hours", [hit(HOURS)])


def test_a_misquote_is_corrected_on_the_second_try():
    llm = Scripted(
        reply(
            "Core hours are 10:30 to 16:30.",
            quote="Core hours are half past ten to half past four.",
        ),
        reply("Core hours are 10:30 to 16:30."),
    )
    result = ask(llm)
    assert result.grounded is True and len(llm.requests) == 2
    name, user = llm.requests[1]
    assert name == "grounded_answer_repair" and "<correction>" in user and "does not appear" in user


def test_an_invented_total_is_corrected_on_the_second_try():
    llm = Scripted(reply("That is 6 hours in total."), reply("Core hours are 10:30 to 16:30."))
    assert ask(llm).grounded is True


def test_when_the_second_try_also_fails_the_first_reason_stands():
    llm = Scripted(reply("Until 9:15.", quote="invented"), reply("Until 9:15."))
    result = ask(llm)
    assert result.grounded is None and "does not appear" in result.reason and len(llm.requests) == 2


def test_an_outage_during_the_repair_keeps_the_first_result():
    result = ask(Scripted(reply("Until 9:15.", quote="invented"), LLMError("down")))
    assert result.grounded is None


@pytest.mark.parametrize(
    "data",
    [
        {"missing": "the process", "supported": False, "answer": "", "evidence": []},
        reply("Core hours are 10:30 to 16:30.", missing="the whole process"),
    ],
)
def test_a_clear_no_is_never_retried(data):
    llm = Scripted(data)
    assert ask(llm).grounded is False and len(llm.requests) == 1


def test_a_confirmed_answer_costs_one_call():
    llm = Scripted(reply("Core hours are 10:30 to 16:30."))
    assert ask(llm).grounded is True and len(llm.requests) == 1
