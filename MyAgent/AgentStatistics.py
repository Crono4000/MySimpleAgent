from time import perf_counter
from langchain_core.messages import AIMessage
from typing import Any


class AgentStatistics:
    input_tokens: int = 0
    output_tokens: int = 0
    decision_input_tokens: int = 0
    decision_output_tokens: int = 0
    path: list[str] = []
    time: float = 0
    speed: float = 0
    start_time: float = perf_counter()
    tool_calls: list[str] = []
    debug_object: Any = None


    def reset(self):
        self.input_tokens: int = 0
        self.output_tokens: int = 0
        self.decision_input_tokens: int = 0
        self.decision_output_tokens: int = 0
        
        self.path: list[str] = []
        self.time: float = 0
        self.speed: float = 0
        self.start_time: float = perf_counter()
        self.tool_calls = []
        self.debug_object = None

    def add_input_tokens(self, tokens: int) -> None:
        self.input_tokens += tokens

    def add_output_tokens(self, tokens: int) -> None:
        self.output_tokens += tokens

    def add_path(self, node: str) -> None:
        self.path.append(node)

    def add_tool_calls(self, response: AIMessage) -> None:
        for tool_call in response.tool_calls:
            self.tool_calls.append(tool_call["name"])

    def finish(self) -> None:
        self.time = perf_counter() - self.start_time
        self.speed = self.output_tokens / self.time

    def show(self) -> None:
        print("[Statistics]")
        print(f"input tokens: {self.input_tokens}")
        print(f"output tokens: {self.output_tokens}")
        print(f"graph path: {self.path}")
        print(f"tool calls: {self.tool_calls}")
        print(f"duration: {self.time}")
        print(f"speed: {self.speed} tokens/s")
        if self.debug_object is not None:
            print(f"debug; {str(self.debug_object)}")
        print("")
