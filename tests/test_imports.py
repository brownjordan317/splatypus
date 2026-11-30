"""Every `from recon... import name` in the code, tests, experiments and paper scripts resolves, including imports inside
functions, which run only when that code path does (2026-11-30: a cleanup removed `consensus.scaled_keys` while
`specular_objects` still imported it inside a function, and only a full run found out)."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def module_names(module: str) -> set[str] | None:
    path = ROOT.joinpath(*module.split('.'))
    file = path.with_suffix('.py') if path.with_suffix('.py').exists() else path / '__init__.py'
    if not file.exists():
        return None
    tree = ast.parse(file.read_text())
    names = {child.stem for child in path.iterdir()} if path.is_dir() else set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names |= {t.id for t in targets if isinstance(t, ast.Name)}
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names |= {(a.asname or a.name).split('.')[0] for a in node.names}
    return names


def test_every_recon_import_resolves():
    files = [*ROOT.joinpath('recon').rglob('*.py'), *ROOT.joinpath('tests').rglob('*.py'),
             *ROOT.joinpath('experiments').glob('*.py'), *ROOT.joinpath('paper', 'scripts').glob('*.py')]
    unresolved = []
    for file in files:
        for node in ast.walk(ast.parse(file.read_text())):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith('recon'):
                names = module_names(node.module)
                for alias in node.names:
                    if names is None or (alias.name != '*' and alias.name not in names):
                        unresolved.append(f'{file.relative_to(ROOT)}:{node.lineno} {node.module}.{alias.name}')
    assert not unresolved, unresolved
