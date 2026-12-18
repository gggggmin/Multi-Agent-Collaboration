"""Read-only interpretation of assertions from the frozen archive.

Acts on synthetic response snapshots. Action statements are omitted because
the saved candidate already ran its original workflow in Flask and Chromium.
Unknown semantics remain unresolved. No model script is executed as Python.
"""
import ast
import fnmatch
import operator
import re
from dataclasses import dataclass

from playwright.sync_api import Error, Locator, Page


class Unsupported(ValueError):
    pass


class RequiredElementMissing(AssertionError):
    pass


class EndLoop(Exception):
    pass


@dataclass(frozen=True)
class ResponsePage:
    doc: Page
    url: str


COMPARISONS = {
    ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Gt: operator.gt, ast.Lt: operator.lt,
    ast.Is: operator.is_, ast.IsNot: operator.is_not,
    ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b,
}
LOCATOR_METHODS = {
    "locator", "filter", "nth", "count", "inner_text", "input_value",
    "is_visible", "is_enabled", "is_disabled", "get_by_role", "get_by_text",
}
ACTIONS = {"goto", "fill", "click", "wait_for_load_state"}


def require_locator(locator):
    if locator.count() == 0:
        raise RequiredElementMissing()
    if locator.count() != 1:
        raise Unsupported("ambiguous locator read")


class Interpreter:
    def __init__(self, doc, url):
        self.values = {"page": ResponsePage(doc, url)}

    def evaluate(self, node):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in self.values:
                raise Unsupported(f"name {node.id}")
            return self.values[node.id]
        if isinstance(node, (ast.Tuple, ast.List)):
            return tuple(self.evaluate(item) for item in node.elts)
        if isinstance(node, ast.Attribute):
            value = self.evaluate(node.value)
            if isinstance(value, Locator) and node.attr == "first":
                return value.first
            if isinstance(value, ResponsePage) and node.attr == "url":
                return value.url
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return not self.evaluate(node.operand)
        if isinstance(node, ast.BoolOp):
            values = (self.evaluate(value) for value in node.values)
            return all(values) if isinstance(node.op, ast.And) else any(values)
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in COMPARISONS:
            return COMPARISONS[type(node.ops[0])](self.evaluate(node.left), self.evaluate(node.comparators[0]))
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return self.evaluate(node.left) + self.evaluate(node.right)
        if isinstance(node, ast.Call):
            return self.call(node)
        raise Unsupported(type(node).__name__)

    def call(self, node):
        if isinstance(node.func, ast.Name) and node.func.id == "range":
            count = self.evaluate(node.args[0])
            if not isinstance(count, int) or not 0 <= count <= 50:
                raise Unsupported("range outside replay limit")
            return range(count)
        if isinstance(node.func, ast.Name) and node.func.id == "any":
            generator = node.args[0]
            if not isinstance(generator, ast.GeneratorExp) or len(generator.generators) != 1:
                raise Unsupported("unsupported any")
            loop = generator.generators[0]
            if not isinstance(loop.target, ast.Name) or loop.ifs or loop.is_async:
                raise Unsupported("unsupported generator")
            for item in self.evaluate(loop.iter):
                self.values[loop.target.id] = item
                if self.evaluate(generator.elt):
                    return True
            return False
        if not isinstance(node.func, ast.Attribute):
            raise Unsupported("call")
        method = node.func.attr
        if isinstance(node.func.value, ast.Name) and node.func.value.id == "re" and method == "search":
            pattern, source = map(self.evaluate, node.args)
            if pattern not in (r'[¥$]\s*([\d,]+(?:\.\d+)?)', r'¥\s*([\d,]+(?:\.\d+)?)'):
                raise Unsupported("unreviewed monetary pattern")
            return re.search(pattern, source)
        owner = self.evaluate(node.func.value)
        args = [self.evaluate(arg) for arg in node.args]
        options = {item.arg: self.evaluate(item.value) for item in node.keywords}
        if isinstance(owner, ResponsePage):
            if method in {"locator", "get_by_role", "get_by_text"}:
                return getattr(owner.doc, method)(*args, **options)
            if method == "wait_for_selector":
                if not owner.doc.locator(args[0]).first.is_visible():
                    raise RequiredElementMissing()
                return None
            if method == "wait_for_url":
                if not fnmatch.fnmatchcase(owner.url, args[0]):
                    raise RequiredElementMissing()
                return None
        if isinstance(owner, Locator):
            if method == "wait_for":
                if not owner.is_visible():
                    raise RequiredElementMissing()
                return None
            if method in LOCATOR_METHODS:
                if method in {"inner_text", "input_value", "is_enabled", "is_disabled"}:
                    require_locator(owner)
                    options["timeout"] = 1000
                return getattr(owner, method)(*args, **options)
        if isinstance(owner, str) and method in {"strip", "replace"}:
            return getattr(owner, method)(*args, **options)
        if isinstance(owner, re.Match) and method == "group":
            return owner.group(*args)
        raise Unsupported(f"{type(owner).__name__}.{method}")

    def steps(self, statements):
        for statement in statements:
            if isinstance(statement, ast.Assert):
                if not self.evaluate(statement.test):
                    raise AssertionError(f"line {statement.lineno}")
            elif isinstance(statement, ast.Assign) and len(statement.targets) == 1:
                target = statement.targets[0]
                if not isinstance(target, ast.Name):
                    raise Unsupported("assignment")
                self.values[target.id] = self.evaluate(statement.value)
            elif isinstance(statement, ast.AugAssign) and isinstance(statement.op, ast.Add):
                self.values[statement.target.id] += self.evaluate(statement.value)
            elif isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call):
                function = statement.value.func
                # Side effects are already represented by the supplied response snapshot.
                if not isinstance(function, ast.Attribute) or function.attr not in ACTIONS:
                    self.evaluate(statement.value)
            elif isinstance(statement, ast.If):
                self.steps(statement.body if self.evaluate(statement.test) else statement.orelse)
            elif isinstance(statement, ast.For) and isinstance(statement.target, ast.Name):
                for value in self.evaluate(statement.iter):
                    self.values[statement.target.id] = value
                    try:
                        self.steps(statement.body)
                    except EndLoop:
                        break
            elif isinstance(statement, ast.Break):
                raise EndLoop()
            else:
                raise Unsupported(type(statement).__name__)


def observe_patch(row, spec, page, url):
    """Return decision and explicit error category for the visible postconditions."""
    module = ast.parse(row["proposed_code"])
    check = next((node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == "check"), None)
    if check is None:
        return None, "missing check"
    statements = check.body
    if spec.kind == "cart_removed":
        # Only the post-deletion observations are in scope. The browsing action
        # and choice of delete control are separately identified as unverified.
        statements = statements[-3:]
        if [type(step) for step in statements] != [ast.Assert, ast.Assign, ast.Assert]:
            return None, "unsupported post-deletion slice"
    try:
        Interpreter(page, url).steps(statements)
    except (AssertionError, RequiredElementMissing) as error:
        return False, str(error) or "required element missing"
    except (Unsupported, Error, TypeError, AttributeError, IndexError) as error:
        return None, str(error).splitlines()[0]
    return True, ""
