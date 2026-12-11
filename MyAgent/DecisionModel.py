import requests
from .AgentState import AgentState, get_response_json


class DecisionModel:
    model: str
    api_key: None | str
    base_url: str

    def __init__(self, model: str, base_url: str, api_key: str | None = None):
        self.model = model
        self.base_url = base_url
        self.api_key = api_key

    def choose(self, instructions: str, state: AgentState, options: dict) -> dict:
        response = requests.post(
            self.base_url + "/v1/systemone",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "state": state,
                "questions": {
                    "route": {
                        "type": "choice",
                        "instructions": "Select the appropriate action.",
                        "criteria": options
                    }
                }
            },
            timeout=120
        )

        response.raise_for_status()

        decision: str = response.json()["answers"]["route"]["choice"]
        return decision
