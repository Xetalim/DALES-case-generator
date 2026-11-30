from __future__ import annotations

import ast
import doctest
from pathlib import Path

from docutils import nodes
from docutils.parsers.rst import Directive


def _python_sources(root: Path) -> list[Path]:
    return sorted(
        path
        for path in (root / "moda").rglob("*.py")
        if not any(part.startswith(".") for part in path.relative_to(root).parts)
    )


def _docstrings(node: ast.AST, name: str):
    docstring = ast.get_docstring(node)
    if docstring:
        yield name, docstring
    if isinstance(node, (ast.Module, ast.ClassDef)):
        for child in node.body:
            if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                yield from _docstrings(child, f"{name}.{child.name}")


def _transcript(examples: list[doctest.Example]) -> str:
    lines: list[str] = []
    for example in examples:
        source = example.source.splitlines()
        lines.append(">>> " + source[0])
        lines.extend("... " + line for line in source[1:])
        if example.want:
            lines.extend(example.want.rstrip("\n").split("\n"))
    return "\n".join(lines)


class DocstringGallery(Directive):
    has_content = False

    def run(self) -> list[nodes.Node]:
        env = self.state.document.settings.env
        root = Path(env.srcdir).parent
        parser = doctest.DocTestParser()
        sections: dict[str, nodes.section] = {}

        for path in _python_sources(root):
            env.note_dependency(path)
            relative = path.relative_to(root).with_suffix("")
            parts = relative.parts[:-1] if relative.name == "__init__" else relative.parts
            module = ".".join(parts)
            tree = ast.parse(path.read_bytes(), filename=str(path))
            for name, docstring in _docstrings(tree, module):
                examples = parser.get_examples(docstring, name)
                if not examples:
                    continue
                category = parts[1] if len(parts) > 2 else "Core"
                if category not in sections:
                    section = nodes.section(ids=[nodes.make_id(f"examples-{category}")])
                    section += nodes.title(text=category)
                    sections[category] = section
                entry = nodes.section(ids=[nodes.make_id(f"example-{name}")])
                entry += nodes.title(text=name)
                preamble = docstring.split(">>>", 1)[0].strip().split("\n\n")[-1].strip()
                if preamble and "Previous docstring" not in preamble and not preamble.startswith("#") and not preamble.endswith("]") and preamble not in {"Examples\n--------", "Examples:"}:
                    entry += nodes.paragraph(text=" ".join(preamble.splitlines()))
                transcript = _transcript(examples)
                block = nodes.literal_block(transcript, transcript)
                block["language"] = "pycon"
                entry += block
                sections[category] += entry
        return list(sections.values())


def _refresh_gallery(app, env, added, changed, removed):
    sources = tuple(str(path) for path in _python_sources(Path(env.srcdir).parent))
    previous = getattr(env, "docstring_gallery_sources", None)
    env.docstring_gallery_sources = sources
    if previous is not None and sources != previous:
        return ["gallery/index"]
    return []


def setup(app):
    app.add_directive("docstring-gallery", DocstringGallery)
    app.connect("env-get-outdated", _refresh_gallery)
    return {"version": "1.0", "parallel_read_safe": True, "parallel_write_safe": True}