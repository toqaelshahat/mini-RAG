from rag_client import ask

def test_flow_returns_an_answer():
    answer = ask("Was Abraham Lincoln the sixteenth President of the United States?")
    print(answer)
    assert isinstance(answer, str)
    assert len(answer.strip()) > 0