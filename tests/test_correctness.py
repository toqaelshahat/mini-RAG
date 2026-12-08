import csv
import time
from pathlib import Path

import pytest
from deepeval import assert_test
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, SingleTurnParams

from judge import GroqJudge
from rag_client import ask

ROOT = Path(__file__).resolve().parent.parent
N_QUESTIONS = 10  # start small because of Groq free-tier rate limits

with open(ROOT / "data" / "eval_set.csv", encoding="utf-8") as f:
    ROWS = list(csv.DictReader(f))[:N_QUESTIONS]

    RESULTS = ROOT / "reports" / "correctness_results.csv"
RESULTS.parent.mkdir(exist_ok=True)
if RESULTS.exists():
    RESULTS.unlink()  # start a fresh file on every run

correctness = GEval(
    name="Correctness",
    criteria=(
        "Decide whether the actual output gives the same answer as the expected output. "
        "The expected output is short (often 'yes', 'no', or a few words). "
        "Extra explanation in the actual output is fine. "
        "Contradicting the expected answer, or not giving it at all, is wrong."
    ),
    evaluation_params=[
        SingleTurnParams.INPUT,
        SingleTurnParams.ACTUAL_OUTPUT,
        SingleTurnParams.EXPECTED_OUTPUT,
    ],
    model=GroqJudge(),
    threshold=0.5,
    async_mode=False,
)

@pytest.mark.parametrize("row", ROWS, ids=[f"q{r['id']}" for r in ROWS])
def test_answer_is_correct(row):
    answer = ask(row["question"])
    test_case = LLMTestCase(
        input=row["question"],
        actual_output=answer,
        expected_output=row["answer"],
    )
    time.sleep(2)  # small pause to stay under the free-tier rate limit
    correctness.measure(test_case)

    new_file = not RESULTS.exists()
    with open(RESULTS, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["id", "question", "expected", "actual", "score", "reason"])
        writer.writerow([row["id"], row["question"], row["answer"], answer,
                         correctness.score, correctness.reason])

    assert correctness.score >= correctness.threshold, correctness.reason

    
