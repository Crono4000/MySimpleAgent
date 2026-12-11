import agent
import os
from pathlib import Path
from traceback import format_exc


DEBUG: bool = True if os.environ.get("DEBUG", "default") == "true" else False


if __name__ == "__main__":
    try:
        while True:
            prompt: str = input("prompt:")

            if prompt.startswith("/ingest "):
                folder: str = prompt.removeprefix("/ingest ").strip()
                path: Path = Path(folder).expanduser().resolve()
                count: int = agent.ingest(str(path))

                print(f"Successfully indexed {count} files.")
                continue

            elif prompt == "/reset":
                agent.reset()
                print("Conversation memory cleared.")
                continue

            elif prompt == "/exit":
                break

            else:
                text: str = agent.answer(prompt)
                if DEBUG:
                    agent.AGENT.show_statistics()
                print("agent:", text)

    except KeyboardInterrupt:
        print("")
        print("The program was terminated by ctrl+c.")
    except EOFError:
        print("")
        print("The program was terminated by reaching EOF")
    except Exception as error:
        print("[error]", error)
        if DEBUG:
            print("")
            print(format_exc())
        print("Terminating program.")
