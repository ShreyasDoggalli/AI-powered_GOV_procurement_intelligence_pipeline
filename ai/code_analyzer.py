"""
ai/code_analyzer.py
────────────────────
AST-based code quality analysis + AI-assisted coding suggestions.

Skills demonstrated:
  • Code Analysis — Python AST parsing, static analysis, complexity metrics
  • AI-assisted Coding — LLM-powered code improvement suggestions
  • Prompt Engineering — code review prompts

Metrics computed:
  - Cyclomatic complexity (approximated)
  - Lines of code / comment ratio
  - Function and class counts
  - Docstring coverage
  - Type hint coverage
  - Naming convention adherence (PEP 8)
"""

import ast
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

# Ensure project root on path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ingestion.utils import setup_logger

logger = setup_logger("code_analyzer")


# ──────────────────────────────────────────────────────────────────────────────
# Data structures
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class CodeIssue:
    """A single code quality issue found during analysis."""
    category: str       # e.g., 'complexity', 'documentation', 'naming'
    severity: str       # 'info', 'warning', 'error'
    message: str
    line: int = 0
    function_name: str = ""


@dataclass
class FileAnalysis:
    """Complete analysis results for a single Python file."""
    file_path: str
    lines_of_code: int = 0
    blank_lines: int = 0
    comment_lines: int = 0
    num_functions: int = 0
    num_classes: int = 0
    num_imports: int = 0
    cyclomatic_complexity: int = 0
    docstring_coverage: float = 0.0
    type_hint_coverage: float = 0.0
    issues: list = field(default_factory=list)
    quality_score: float = 0.0

    def to_dict(self) -> dict:
        """Convert to dictionary for reporting."""
        return {
            "file_path": self.file_path,
            "lines_of_code": self.lines_of_code,
            "blank_lines": self.blank_lines,
            "comment_lines": self.comment_lines,
            "num_functions": self.num_functions,
            "num_classes": self.num_classes,
            "num_imports": self.num_imports,
            "cyclomatic_complexity": self.cyclomatic_complexity,
            "docstring_coverage": round(self.docstring_coverage, 1),
            "type_hint_coverage": round(self.type_hint_coverage, 1),
            "quality_score": round(self.quality_score, 1),
            "num_issues": len(self.issues),
            "issues": [
                {
                    "category": i.category,
                    "severity": i.severity,
                    "message": i.message,
                    "line": i.line,
                }
                for i in self.issues
            ],
        }


# ──────────────────────────────────────────────────────────────────────────────
# AST-based analysis
# ──────────────────────────────────────────────────────────────────────────────

class PythonAnalyzer(ast.NodeVisitor):
    """
    AST visitor that collects code quality metrics from a Python source file.
    """

    def __init__(self):
        self.functions: list[ast.FunctionDef] = []
        self.classes: list[ast.ClassDef] = []
        self.imports: int = 0
        self.complexity: int = 1  # base complexity
        self.has_docstring: list[bool] = []
        self.has_type_hints: list[bool] = []
        self.issues: list[CodeIssue] = []

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.functions.append(node)
        self._check_function(node)
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.functions.append(node)
        self._check_function(node)
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.classes.append(node)
        self._check_class(node)
        self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        self.imports += len(node.names)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        self.imports += len(node.names) if node.names else 1
        self.generic_visit(node)

    # --- Complexity contributors ---
    def visit_If(self, node: ast.If) -> None:
        self.complexity += 1
        self.generic_visit(node)

    def visit_For(self, node: ast.For) -> None:
        self.complexity += 1
        self.generic_visit(node)

    def visit_While(self, node: ast.While) -> None:
        self.complexity += 1
        self.generic_visit(node)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        self.complexity += 1
        self.generic_visit(node)

    def visit_With(self, node: ast.With) -> None:
        self.complexity += 1
        self.generic_visit(node)

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        # Each `and`/`or` adds a path
        self.complexity += len(node.values) - 1
        self.generic_visit(node)

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self.complexity += len(node.generators)
        self.generic_visit(node)

    # --- Checks ---

    def _check_function(self, node) -> None:
        """Check a function for quality issues."""
        # Docstring check
        has_doc = (
            node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, (ast.Constant, ast.Str))
        )
        self.has_docstring.append(has_doc)
        if not has_doc and not node.name.startswith("_"):
            self.issues.append(CodeIssue(
                category="documentation",
                severity="warning",
                message=f"Function '{node.name}' is missing a docstring",
                line=node.lineno,
                function_name=node.name,
            ))

        # Type hint check
        has_return_hint = node.returns is not None
        has_arg_hints = any(
            arg.annotation is not None
            for arg in node.args.args
            if arg.arg != "self"
        )
        has_hints = has_return_hint or has_arg_hints
        self.has_type_hints.append(has_hints)
        if not has_hints and not node.name.startswith("_"):
            self.issues.append(CodeIssue(
                category="type_safety",
                severity="info",
                message=f"Function '{node.name}' has no type hints",
                line=node.lineno,
                function_name=node.name,
            ))

        # Complexity check (function-level)
        func_complexity = self._function_complexity(node)
        if func_complexity > 10:
            self.issues.append(CodeIssue(
                category="complexity",
                severity="warning",
                message=f"Function '{node.name}' has high complexity ({func_complexity})",
                line=node.lineno,
                function_name=node.name,
            ))

        # Length check
        if hasattr(node, 'end_lineno') and node.end_lineno:
            func_len = node.end_lineno - node.lineno
            if func_len > 50:
                self.issues.append(CodeIssue(
                    category="maintainability",
                    severity="warning",
                    message=f"Function '{node.name}' is too long ({func_len} lines)",
                    line=node.lineno,
                    function_name=node.name,
                ))

        # Naming convention check (PEP 8: snake_case for functions)
        if not node.name.startswith("_") and not _is_snake_case(node.name):
            self.issues.append(CodeIssue(
                category="naming",
                severity="info",
                message=f"Function '{node.name}' doesn't follow snake_case convention",
                line=node.lineno,
                function_name=node.name,
            ))

    def _check_class(self, node: ast.ClassDef) -> None:
        """Check a class for quality issues."""
        # Docstring check
        has_doc = (
            node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, (ast.Constant, ast.Str))
        )
        if not has_doc:
            self.issues.append(CodeIssue(
                category="documentation",
                severity="warning",
                message=f"Class '{node.name}' is missing a docstring",
                line=node.lineno,
            ))

        # Naming convention (PEP 8: CamelCase for classes)
        if not _is_camel_case(node.name):
            self.issues.append(CodeIssue(
                category="naming",
                severity="info",
                message=f"Class '{node.name}' doesn't follow CamelCase convention",
                line=node.lineno,
            ))

    @staticmethod
    def _function_complexity(node) -> int:
        """Compute approximate cyclomatic complexity for a single function."""
        complexity = 1
        for child in ast.walk(node):
            if isinstance(child, (ast.If, ast.For, ast.While, ast.ExceptHandler, ast.With)):
                complexity += 1
            elif isinstance(child, ast.BoolOp):
                complexity += len(child.values) - 1
        return complexity


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _is_snake_case(name: str) -> bool:
    """Check if a name follows snake_case convention."""
    return name == name.lower() or name.startswith("test")


def _is_camel_case(name: str) -> bool:
    """Check if a name follows CamelCase convention."""
    return name[0].isupper() and "_" not in name if name else False


def _count_lines(source: str) -> tuple[int, int, int]:
    """Count total, blank, and comment lines."""
    lines = source.split("\n")
    total = len(lines)
    blank = sum(1 for l in lines if not l.strip())
    comment = sum(1 for l in lines if l.strip().startswith("#"))
    return total, blank, comment


# ──────────────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────────────

def analyze_code_quality(file_path: str | Path) -> FileAnalysis:
    """
    Perform AST-based static analysis on a Python file.

    Parameters
    ----------
    file_path : str or Path
        Path to the Python file to analyze.

    Returns
    -------
    FileAnalysis
        Comprehensive analysis results.
    """
    file_path = Path(file_path)
    analysis = FileAnalysis(file_path=str(file_path))

    try:
        source = file_path.read_text(encoding="utf-8")
    except (FileNotFoundError, UnicodeDecodeError) as e:
        analysis.issues.append(CodeIssue(
            category="error", severity="error", message=str(e)
        ))
        return analysis

    # Line counts
    analysis.lines_of_code, analysis.blank_lines, analysis.comment_lines = _count_lines(source)

    # AST analysis
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        analysis.issues.append(CodeIssue(
            category="syntax", severity="error", message=f"Syntax error: {e}", line=e.lineno or 0
        ))
        return analysis

    analyzer = PythonAnalyzer()
    analyzer.visit(tree)

    analysis.num_functions = len(analyzer.functions)
    analysis.num_classes = len(analyzer.classes)
    analysis.num_imports = analyzer.imports
    analysis.cyclomatic_complexity = analyzer.complexity
    analysis.issues = analyzer.issues

    # Coverage metrics
    if analyzer.has_docstring:
        analysis.docstring_coverage = 100 * sum(analyzer.has_docstring) / len(analyzer.has_docstring)
    if analyzer.has_type_hints:
        analysis.type_hint_coverage = 100 * sum(analyzer.has_type_hints) / len(analyzer.has_type_hints)

    # Quality score (weighted formula)
    score = 100.0
    score -= min(20, len([i for i in analysis.issues if i.severity == "error"]) * 10)
    score -= min(20, len([i for i in analysis.issues if i.severity == "warning"]) * 3)
    score -= min(10, len([i for i in analysis.issues if i.severity == "info"]) * 1)
    score += min(15, analysis.docstring_coverage * 0.15)
    score += min(10, analysis.type_hint_coverage * 0.10)
    score -= max(0, (analysis.cyclomatic_complexity - 10) * 2)
    analysis.quality_score = max(0, min(100, score))

    logger.info(
        "Analyzed %s — score: %.1f, %d issues",
        file_path.name, analysis.quality_score, len(analysis.issues),
    )

    return analysis


def generate_code_suggestions(
    analysis: FileAnalysis,
    use_llm: bool = True,
) -> str:
    """
    Generate AI-assisted code improvement suggestions.

    Parameters
    ----------
    analysis : FileAnalysis
        Results from analyze_code_quality.
    use_llm : bool
        If True, use LLM for suggestions. If False, generate rule-based suggestions.

    Returns
    -------
    str
        Formatted improvement suggestions.
    """
    if use_llm:
        from ai.prompts import CODE_REVIEW_SYSTEM, CODE_REVIEW_USER, format_prompt, build_messages
        from ai.llm_contract_analyzer import LLMClient

        issues_text = "\n".join(
            f"  - [{i.severity.upper()}] Line {i.line}: {i.message}"
            for i in analysis.issues
        ) or "No issues found."

        user_prompt = format_prompt(
            CODE_REVIEW_USER,
            file_path=analysis.file_path,
            complexity=analysis.cyclomatic_complexity,
            loc=analysis.lines_of_code,
            num_functions=analysis.num_functions,
            num_classes=analysis.num_classes,
            docstring_coverage=analysis.docstring_coverage,
            type_hint_coverage=analysis.type_hint_coverage,
            issues=issues_text,
        )

        client = LLMClient()
        messages = build_messages(CODE_REVIEW_SYSTEM, user_prompt)
        return client.chat(messages)

    # Rule-based fallback
    suggestions = [f"## Code Quality Report: {Path(analysis.file_path).name}\n"]
    suggestions.append(f"**Quality Score: {analysis.quality_score:.0f}/100**\n")

    if analysis.docstring_coverage < 80:
        suggestions.append(
            f"📝 **Improve documentation**: Docstring coverage is {analysis.docstring_coverage:.0f}%. "
            f"Add docstrings to all public functions."
        )
    if analysis.type_hint_coverage < 80:
        suggestions.append(
            f"🏷️ **Add type hints**: Type hint coverage is {analysis.type_hint_coverage:.0f}%. "
            f"Add type annotations for better IDE support and code clarity."
        )
    if analysis.cyclomatic_complexity > 15:
        suggestions.append(
            f"🔀 **Reduce complexity**: Cyclomatic complexity is {analysis.cyclomatic_complexity}. "
            f"Consider breaking complex functions into smaller ones."
        )
    for issue in analysis.issues:
        if issue.severity == "warning":
            suggestions.append(f"⚠️ Line {issue.line}: {issue.message}")

    return "\n\n".join(suggestions)


def analyze_project(
    project_root: Optional[str | Path] = None,
    exclude_dirs: Optional[list[str]] = None,
) -> dict:
    """
    Analyze all Python files in the project.

    Parameters
    ----------
    project_root : str or Path, optional
        Root directory to scan. Defaults to project root.
    exclude_dirs : list[str], optional
        Directory names to skip.

    Returns
    -------
    dict
        Project-level analysis with per-file results.
    """
    if project_root is None:
        project_root = PROJECT_ROOT
    project_root = Path(project_root)

    exclude = set(exclude_dirs or [
        "__pycache__", ".git", "venv", "env", "dbt_env", "gov",
        "node_modules", ".pytest_cache", "data",
    ])

    py_files = []
    for root, dirs, files in os.walk(project_root):
        dirs[:] = [d for d in dirs if d not in exclude]
        for f in files:
            if f.endswith(".py"):
                py_files.append(Path(root) / f)

    logger.info("Scanning %d Python files in %s", len(py_files), project_root)

    file_results = []
    total_loc = 0
    total_issues = 0
    total_score = 0.0

    for fp in sorted(py_files):
        analysis = analyze_code_quality(fp)
        file_results.append(analysis.to_dict())
        total_loc += analysis.lines_of_code
        total_issues += len(analysis.issues)
        total_score += analysis.quality_score

    avg_score = total_score / max(len(file_results), 1)

    project_summary = {
        "project_root": str(project_root),
        "files_analyzed": len(file_results),
        "total_lines_of_code": total_loc,
        "total_issues": total_issues,
        "average_quality_score": round(avg_score, 1),
        "files": file_results,
    }

    logger.info(
        "Project analysis complete: %d files, %d LOC, avg score: %.1f",
        len(file_results), total_loc, avg_score,
    )

    return project_summary


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import json

    if len(sys.argv) > 1:
        # Analyze a specific file
        result = analyze_code_quality(sys.argv[1])
        print(json.dumps(result.to_dict(), indent=2))
        print("\n" + generate_code_suggestions(result, use_llm=False))
    else:
        # Analyze entire project
        results = analyze_project()
        print(f"\n{'='*60}")
        print(f"  PROJECT CODE QUALITY REPORT")
        print(f"{'='*60}")
        print(f"  Files analyzed:    {results['files_analyzed']}")
        print(f"  Total LOC:         {results['total_lines_of_code']}")
        print(f"  Total issues:      {results['total_issues']}")
        print(f"  Avg quality score: {results['average_quality_score']}/100")
        print(f"{'='*60}")
        for f in results["files"]:
            score = f["quality_score"]
            icon = "✅" if score >= 80 else "⚠️" if score >= 60 else "❌"
            print(f"  {icon} {Path(f['file_path']).name:30s} score={score:5.1f}  issues={f['num_issues']}")
