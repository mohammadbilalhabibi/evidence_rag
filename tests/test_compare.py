"""The four rules: every one of them must be able to say no."""

from experiments.compare import PROMPTS, decide


def answers(refusing: float, forced: float, replies: int = 26) -> dict:
    """Results of 40 questions; both languages get the same shares."""
    out = {}
    for prompt, share in zip(PROMPTS, (refusing, forced)):
        proven = {"complete": [share], "topic missing": [0.0]}
        result = {"questions": 40, "questions with a proven sentence": proven,
                  "checks": {"complete": {"questions": replies}}}
        out[prompt] = {"en": result, "de_en": result}
    return out


def test_the_picture_needs_both_rules():
    support = {"both checks, wrong source": [0.03]}
    both = "text and pictures"
    for loss, gain, system in ((0.01, 0.02, both), (0.035, 0.02, "text"), (0.01, 0.005, "text"),
                               (0.02, 0.01, both)):
        found = decide([loss], [gain], answers(0.1, 0.3), support)
        assert found["2 system"]["final system"] == system


def test_equal_prompts_keep_the_one_that_may_refuse():
    refusing, forced = PROMPTS
    support = {"both checks, wrong source": [0.03]}
    assert decide([0], [0], answers(0.2, 0.21), support)["3 prompt"]["chosen"] == refusing
    assert decide([0], [0], answers(0.2, 0.25), support)["3 prompt"]["chosen"] == forced


def test_short_answers_need_enough_proofs_and_a_strict_check():
    def shown(share: float, wrong: float) -> bool:
        found = decide([0], [0], answers(0.0, share), {"both checks, wrong source": [wrong]})
        return found["4 short answers"]["shown"]
    assert shown(0.275, 0.03)                                      # 11 of 26 replies
    assert not shown(0.25, 0.03)                                   # 10 of 26 replies
    assert not shown(0.275, 0.21)
