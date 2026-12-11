from .AgentState import AgentState
from .Agent import Agent
from .TerminalChat import TerminalChat


def main():
    try:
        terminal: TerminalChat = TerminalChat()
    except Exception as error:
        print("[error]", error)
    else:
        terminal.run()


if __name__ == "__main__":
    main()
