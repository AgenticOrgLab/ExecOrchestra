from textwrap import dedent

import pytest

from sgar_mvp.src.executors import SmartExecutor
from sgar_mvp.src.orchestrator import DAGOrchestrator


@pytest.mark.parametrize(
    ("artifact", "expected"),
    [
        ("def add(a, b):\n    # TODO: add type annotations\n    return a + b\n", None),
        ('"""Example log.\nTODO: this is part of the string\n"""\nprint("OK")\n', None),
        ("answer = 42  # TODO: add docs\n", None),
        ("TODO = 42\n", None),
        ("def noop():\n    pass\n", None),
        ("def noop():\n    # TODO: improve the docstring\n    pass\n", None),
        ("def noop(\n    # TODO: implement a typed argument\n    *args,\n):\n    pass\n", None),
        (
            dedent('''
                from abc import abstractmethod

                class Service:
                    @abstractmethod
                    def run(self):
                        # TODO: implement in each subclass
                        ...
                '''),
            None,
        ),
        ("# TODO: implement the solution\n", "TODO placeholder in code"),
        ("TODO\n", "TODO placeholder in code"),
        ("def solve():\n    # TODO: implement\n    pass\n", "TODO placeholder in code"),
        (
            'async def solve():\n    """Compute the result."""\n    # todo: fill in the result\n    ...\n',
            "TODO placeholder in code",
        ),
        ("def solve():\n    pass\n    # TODO: implement\n", "TODO placeholder in code"),
        (
            'def solve():\n    # TODO: implement the solution\n    raise NotImplementedError("solve")\n',
            "TODO placeholder in code",
        ),
        ('def unsupported():\n    raise NotImplementedError("optional")\n', None),
        ("# TODO: add logging\nfrom your_module import run\n", "placeholder module import"),
        ('print("path/to/my_file")\n', "placeholder path"),
    ],
)
def test_python_placeholder_validation(artifact, expected):
    assert SmartExecutor.validate_artifact(artifact, "code") == (True, "OK")
    orchestrator = DAGOrchestrator.__new__(DAGOrchestrator)
    assert orchestrator._detect_placeholder_content(artifact, "code") == expected


def test_non_code_todo_content_is_allowed():
    orchestrator = DAGOrchestrator.__new__(DAGOrchestrator)
    assert orchestrator._detect_placeholder_content("# TODO: add examples\n", "markdown") is None
