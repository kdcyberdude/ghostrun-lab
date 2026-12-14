"""Render the research worker as one importable script for an offline Kaggle notebook."""

import ast
from pathlib import Path
from textwrap import indent


def standalone_source():
    directory = Path(__file__).resolve().parent
    source = (directory / 'kage_full_game.py').read_text()
    for line in source.splitlines():
        if not line.startswith('    from kage_'):
            continue
        name = ast.parse(line.strip()).body[0].module
        helper = (directory / f'{name}.py').read_text()
        # The mounted runtime predates the shared progress objective.
        helper = helper.replace('from progress_reward import progress_reward\n',
                                (directory.parent / 'progress_reward.py').read_text() + '\n')
        source = source.replace(line + '\n', indent(helper, '    ') + '\n', 1)
    compile(source, '<offline Kage worker>', 'exec')
    return source
