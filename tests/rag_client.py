import requests

LANGFLOW_URL = "http://127.0.0.1:7860"
FLOW_ID = "651fd00c-ce45-417e-939f-0ce0c2235226"

def ask(question: str) -> str:
    resp = requests.post(
        f"{LANGFLOW_URL}/api/v1/run/{FLOW_ID}",
        json={"input_value": question, "input_type": "chat", "output_type": "chat"},
        timeout=120,
    )
    resp.raise_for_status()
    data = resp.json()
    return data["outputs"][0]["outputs"][0]["results"]["message"]["text"]