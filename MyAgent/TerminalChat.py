from .Agent import Agent
from dotenv import load_dotenv
import os
from traceback import format_exc


class TerminalChat:
    essential_keys: list[str] = [
        "OLLAMA_MODEL", "OLLAMA_BASE_URL", "TAVILY_API_KEY",
        "OLLAMA_DECISION_MODEL", "OLLAMA_EMBEDDING_MODEL"
    ]
    agent: Agent
    debug: bool
    reasoning: bool

    def __init__(self) -> None:
        self.debug = False
        self.reasoning = True

        self.load_configuration()
        self.agent = Agent(
            os.getenv("OLLAMA_MODEL"),
            os.getenv("OLLAMA_BASE_URL"),
            os.getenv("OLLAMA_DECISION_MODEL"),
            os.getenv("OLLAMA_EMBEDDING_MODEL"),
            api_key = os.getenv("OLLAMA_API_KEY"),
            reasoning = self.reasoning
        )

        if os.getenv("INGEST"):
            self.agent.ingest(os.getenv("INGEST"))
            print("INGEST:", os.getenv("INGEST"))

        if os.getenv("RESET") == "true":
            self.agent.reset()
            print("RESET")

    def load_configuration(self) -> None:
        load_dotenv()

        for key in self.essential_keys:
            if not os.getenv(key):
                raise Exception(f"Important key not found on the environment variables: {key}")

        if os.getenv("DEBUG"):
            self.debug = True if os.getenv("DEBUG").lower() == "true" else False
            print("DEBUG MODE:", self.debug)

        if os.getenv("REASONING"):
            self.reasoning = True if os.getenv("REASONING").lower() == "true" else False
            print("REASONING:", self.reasoning)

    def run(self) -> None:
        try:
            while True:
                prompt: str = input("prompt:")
                answer: str = self.agent.ask(prompt)
                if self.debug:
                    self.agent.show_statistics()
                print("agent:", answer)
        except KeyboardInterrupt:
            print("")
            print("The program was terminated by ctrl+c.")
        except EOFError:
            print("")
            print("The program was terminated by reaching EOF")
        except Exception as error:
            print("[error]", error)
            if self.debug:
                print("")
                print(format_exc())
            print("Terminating program.")
