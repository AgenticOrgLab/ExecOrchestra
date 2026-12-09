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
        ("# 待实现\n", "TODO placeholder in code"),
        ("def solve():\r\n    # 待实现\r\n    pass\r\n", "TODO placeholder in code"),
        ("async def solve():\n    # 占位符：补齐计算逻辑\n    ...\n", "TODO placeholder in code"),
        (
            "def solve():\n    # 待实现: 补齐计算逻辑\n    raise NotImplementedError\n",
            "TODO placeholder in code",
        ),
        ("def solve():\n    # TODO: 待实现\n    pass\n", "TODO placeholder in code"),
        ("def solve():\n    # 待实现：增加缓存\n    return 42\n", None),
        ("def noop():\n    # 占位符由模板引擎展开\n    pass\n", None),
        ('"""示例：\n# 待实现\n"""\nprint("请填入你的 API 密钥")\n', None),
        ("from abc import abstractmethod\n@abstractmethod\ndef solve():\n    # 待实现\n    ...\n", None),
        ("# TODO: add logging\nfrom your_module import run\n", "placeholder module import"),
        ('print("path/to/my_file")\n', "placeholder path"),
    ],
)
def test_python_placeholder_validation(artifact, expected):
    assert SmartExecutor.validate_artifact(artifact, "code") == (True, "OK")
    orchestrator = DAGOrchestrator.__new__(DAGOrchestrator)
    assert orchestrator._detect_placeholder_content(artifact, "code") == expected


@pytest.mark.parametrize("content", ["# TODO: add examples\n", "# 待实现\n"])
def test_non_code_todo_content_is_allowed(content):
    orchestrator = DAGOrchestrator.__new__(DAGOrchestrator)
    assert orchestrator._detect_placeholder_content(content, "markdown") is None
