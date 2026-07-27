"""Validate both study notebooks: embedded modules compile, and the notebook flow
resolves top to bottom with no undefined name."""
import ast
import builtins
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


class Scope(ast.NodeVisitor):
    def __init__(self, defined):
        self.d, self.u = defined, []

    def visit_FunctionDef(self, n):
        self.d.add(n.name)
    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, n):
        self.d.add(n.name)

    def visit_Lambda(self, n):
        pass

    def _comp(self, n):
        for g in n.generators:
            for t in ast.walk(g.target):
                if isinstance(t, ast.Name):
                    self.d.add(t.id)
            self.visit(g.iter)
            for c in g.ifs:
                self.visit(c)
        for f in ("elt", "key", "value"):
            if hasattr(n, f):
                self.visit(getattr(n, f))
    visit_ListComp = visit_SetComp = visit_DictComp = visit_GeneratorExp = _comp

    def visit_Name(self, n):
        if isinstance(n.ctx, ast.Store):
            self.d.add(n.id)
        elif isinstance(n.ctx, ast.Load) and n.id not in self.d:
            self.u.append(n.id)

    def visit_Import(self, n):
        for a in n.names:
            self.d.add((a.asname or a.name).split(".")[0])

    def visit_ImportFrom(self, n):
        for a in n.names:
            self.d.add(a.asname or a.name)

    def visit_ExceptHandler(self, n):
        if n.name:
            self.d.add(n.name)
        self.generic_visit(n)

    def visit_With(self, n):
        for it in n.items:
            if it.optional_vars:
                for t in ast.walk(it.optional_vars):
                    if isinstance(t, ast.Name):
                        self.d.add(t.id)
        self.generic_visit(n)

    def visit_For(self, n):
        self.visit(n.iter)
        for t in ast.walk(n.target):
            if isinstance(t, ast.Name):
                self.d.add(t.id)
        for s in n.body + n.orelse:
            self.visit(s)


ok = True
for name in ("notebook_A_narrow_v2.ipynb", "notebook_B_breadth.ipynb"):
    path = ROOT / name
    nb = json.load(open(path, encoding="utf-8"))
    cells = nb["cells"]
    print("=" * 72)
    print(name)
    print("=" * 72)

    writefiles = [i for i, c in enumerate(cells)
                  if "".join(c["source"]).startswith("%%writefile")]
    for i in writefiles:
        s = "".join(cells[i]["source"])
        mod = s.split("\n")[0].split()[-1]
        try:
            ast.parse(s.split("\n", 1)[1])
            print(f"  module OK   {mod}")
        except SyntaxError as e:
            ok = False
            print(f"  module FAIL {mod}: {e}")

    defined = set(dir(builtins)) | {"get_ipython", "In", "Out"}
    errs = []
    for i, c in enumerate(cells):
        if c["cell_type"] != "code" or i in writefiles:
            continue
        code = "\n".join(l for l in "".join(c["source"]).split("\n")
                         if not l.strip().startswith(("%", "!")))
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            errs.append((i, "SYNTAX", str(e)[:70]))
            continue
        v = Scope(defined)
        for st in tree.body:
            v.visit(st)
        for u in dict.fromkeys(v.u):
            errs.append((i, "UNDEF", u))
    if errs:
        ok = False
        print("  FLOW FAIL:", errs)
    else:
        print("  flow OK     resolves top to bottom, no undefined names")
    print(f"  {len(cells)} cells, {sum(1 for c in cells if c['cell_type']=='code')} code, "
          f"{path.stat().st_size/1024:.0f} KB\n")

# the two notebooks must differ in exactly the grid line
a = json.load(open(ROOT / "notebook_A_narrow_v2.ipynb", encoding="utf-8"))["cells"]
b = json.load(open(ROOT / "notebook_B_breadth.ipynb", encoding="utf-8"))["cells"]
sa = ["".join(c["source"]) for c in a]
sb = ["".join(c["source"]) for c in b]
diff = [i for i, (x, y) in enumerate(zip(sa, sb)) if x != y]
print("=" * 72)
print("A vs B: differing cells ->", diff)
for i in diff:
    ga = [l for l in sa[i].split("\n") if "build_grid" in l]
    gb = [l for l in sb[i].split("\n") if "build_grid" in l]
    if ga or gb:
        print(f"  cell {i} grid:  A: {ga}\n              B: {gb}")
print("shared code cells:", len(sa) - len(diff), "/", len(sa))

sys.exit(0 if ok else 1)
