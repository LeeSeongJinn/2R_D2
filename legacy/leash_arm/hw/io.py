"""사람과 주고받는 입출력. 실제는 터미널, 테스트는 대본(ScriptIO)."""
from __future__ import annotations

from typing import Iterable


class ConsoleIO:
    def ask(self, prompt: str) -> str:
        return input(prompt + " ").strip()

    def say(self, msg: str) -> None:
        print(msg)


class ScriptIO:
    """정해 둔 대답을 차례로 돌려준다. 대답이 떨어지면 빈 문자열(Enter)."""

    def __init__(self, answers: Iterable[str] = ()):
        self.answers = list(answers)
        self.out: list[str] = []
        self.asked: list[str] = []

    def ask(self, prompt: str) -> str:
        self.asked.append(prompt)
        return self.answers.pop(0) if self.answers else ""

    def say(self, msg: str) -> None:
        self.out.append(msg)

    @property
    def text(self) -> str:
        return "\n".join(self.out)


def yes(answer: str) -> bool:
    return answer.strip().lower() in ("y", "yes", "네", "예", "응", "ㅇ", "ㅇㅇ")
