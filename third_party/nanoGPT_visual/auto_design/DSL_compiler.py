"""
dsl_compiler_skeleton.py  (~300 lines)

A minimal, strongly-typed Optimizer DSL -> PyTorch Optimizer compiler skeleton.

Scope:
- Parses a tiny DSL (line-based) into AST
- Type-checks shapes/kinds at a coarse level (1D vs 2D) and operator constraints
- Lowers to a simple SSA-like IR
- Generates a torch.optim.Optimizer subclass (eager backend)

Intended usage in nanochat:
- Your code agent outputs DSL programs (text)
- This compiler validates + compiles them into an optimizer class
- Evaluator trains nanochat with the generated optimizer and returns reward

This is a skeleton: extend with more ops (Muon's polar, Shampoo blocks, etc.)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union, Any
import re
import textwrap


# =========================
# 1) Types and Kinds
# =========================

class DSLType:
    """Base type marker."""

@dataclass(frozen=True)
class ScalarT(DSLType):
    pass

@dataclass(frozen=True)
class TensorT(DSLType):
    """Tensor type with a coarse 'kind' (rank-based) to enforce strong typing."""
    kind: str  # "Vec1D" | "Mat2D" | "Any"

    def __str__(self) -> str:
        return f"Tensor[{self.kind}]"

SCALAR = ScalarT()
T_ANY = TensorT("Any")
T_VEC = TensorT("Vec1D")
T_MAT = TensorT("Mat2D")
T_ROW = TensorT("MatRow")
T_COL = TensorT("MatCol")
T_MATL = TensorT("MatLeftSquare")
T_MATR = TensorT("MatRightSquare")

MATRIX_LIKE_KINDS = {"Mat2D", "MatRow", "MatCol", "MatLeftSquare", "MatRightSquare"}


def infer_kind_from_param(p) -> str:
    """Infer coarse kind from PyTorch parameter tensor rank."""
    # You will call this at runtime when routing params.
    if p.ndim == 1:
        return "Vec1D"
    if p.ndim == 2:
        return "Mat2D"
    return "Any"


# =========================
# 2) AST Nodes
# =========================

class Expr:
    pass

@dataclass
class Var(Expr):
    name: str

@dataclass
class Const(Expr):
    value: float

@dataclass
class Call(Expr):
    fn: str
    args: List[Expr]

@dataclass
class BinOp(Expr):
    op: str  # "+", "-", "*", "/", "@"
    left: Expr
    right: Expr

@dataclass
class UnaryOp(Expr):
    op: str  # "neg"
    x: Expr

@dataclass
class StateDecl:
    name: str
    expr: Expr
    # "grad"          → same shape as parameter (default)
    # "scalar"        → per-parameter scalar state
    # "global_scalar" → optimizer-wide scalar state shared across params
    # "row"           → reduced row state, shape (rows, 1)
    # "col"           → reduced col state, shape (1, cols)
    # "block"         → compressed block grid state, shape (ceil(rows/br), ceil(cols/bc))
    # "mat_left"      → square matrix (out_dim, out_dim), for left Kronecker factor
    # "mat_right"     → square matrix (in_dim,  in_dim),  for right Kronecker factor
    shape_hint: str = "grad"
    # True  → declared with 'state X = ...' keyword; gets a persistent buffer
    # False → bare assignment 'X = ...'; computed fresh each step (local variable)
    is_persistent: bool = True
    # Used only when shape_hint == "block"
    block_rows: Optional[str] = None
    block_cols: Optional[str] = None

@dataclass
class HparamDecl:
    """
    Hyperparameter declaration in DSL.
    Syntax:
      hparam lr    = 1e-3              # fixed default
      hparam lr    = 1e-3  [1e-5, 1e-1]   # default + optional search range
    The default value is baked into the generated optimizer's __init__.
    The range is stored for potential HPO (not used at compile time).
    """
    name: str
    default: float
    low: Optional[float] = None   # optional lower bound for HPO
    high: Optional[float] = None  # optional upper bound for HPO

@dataclass
class Program:
    # state <name> = <expr>
    states: List[StateDecl]
    # update = <expr>
    update: Expr
    # optional metadata for validation / grouping
    meta: Dict[str, Any]
    # hparam declarations (agent-specified defaults / search ranges)
    hparams: List[HparamDecl] = None

    def __post_init__(self):
        if self.hparams is None:
            self.hparams = []


# =========================
# 3) Tiny Parser (line-based)
# =========================

TOKEN_RE = re.compile(
    r"\s*(?:"
    r"(\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)"  # numbers: int, float, sci-notation
    r"|([A-Za-z_]\w*)"                                          # identifiers
    r"|(//|<=|>=|!=|==|<|>|\S)"                                 # multi-char and single-char operators
    r")"
)

class ParseError(Exception):
    pass

class Lexer:
    def __init__(self, s: str):
        self.tokens = []
        for m in TOKEN_RE.finditer(s):
            num, ident, sym = m.groups()
            if num is not None:
                self.tokens.append(("NUM", num))
            elif ident is not None:
                self.tokens.append(("ID", ident))
            else:
                self.tokens.append(("SYM", sym))
        self.i = 0

    def peek(self) -> Optional[Tuple[str, str]]:
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def pop(self) -> Tuple[str, str]:
        tok = self.peek()
        if tok is None:
            raise ParseError("Unexpected EOF")
        self.i += 1
        return tok

    def accept(self, kind: str, val: Optional[str] = None) -> bool:
        tok = self.peek()
        if tok is None:
            return False
        if tok[0] != kind:
            return False
        if val is not None and tok[1] != val:
            return False
        self.pop()
        return True

    def expect(self, kind: str, val: Optional[str] = None) -> Tuple[str, str]:
        tok = self.pop()
        if tok[0] != kind or (val is not None and tok[1] != val):
            raise ParseError(f"Expected {kind} {val}, got {tok}")
        return tok


# Pratt parser for expressions: supports + - * / and function calls like EMA(x, beta)
# and a special token "grad" and "param" (treated as variables).
PRECEDENCE = {
    "^": 25,   # power (e.g. grad^2 → square)
    "@": 30,   # matmul
    "*": 20,
    "/": 20,
    "//": 20,
    "%": 20,
    "+": 10,
    "-": 10,
    # Comparison operators (lower precedence than arithmetic)
    "<":  5,
    ">":  5,
    "<=": 5,
    ">=": 5,
    "==": 5,
    "!=": 5,
    "and": 4,
    "or": 3,
}

def parse_expr(lex: Lexer, min_prec: int = 0) -> Expr:
    # prefix
    tok = lex.peek()
    if tok is None:
        raise ParseError("Empty expression")

    if lex.accept("SYM", "-"):
        left = UnaryOp("neg", parse_expr(lex, 100))
    elif lex.accept("ID", "not"):
        left = UnaryOp("not", parse_expr(lex, 100))
    elif tok[0] == "NUM":
        left = Const(float(lex.pop()[1]))
    elif tok[0] == "ID":
        name = lex.pop()[1]
        if lex.accept("SYM", "("):
            args: List[Expr] = []
            if not lex.accept("SYM", ")"):
                while True:
                    args.append(parse_expr(lex, 0))
                    if lex.accept("SYM", ")"):
                        break
                    lex.expect("SYM", ",")
            left = Call(name, args)
        else:
            left = Var(name)
    elif lex.accept("SYM", "("):
        left = parse_expr(lex, 0)
        lex.expect("SYM", ")")
    else:
        raise ParseError(f"Unexpected token {tok}")

    # infix
    while True:
        tok = lex.peek()
        if tok is None:
            break
        if tok[0] not in {"SYM", "ID"} or tok[1] not in PRECEDENCE:
            break
        op = tok[1]
        prec = PRECEDENCE[op]
        if prec < min_prec:
            break
        lex.pop()
        right = parse_expr(lex, prec + 1)
        left = BinOp(op, left, right)

    return left


def parse_program(dsl_text: str) -> Program:
    """
    DSL format (minimal):
      # comments
      state m = EMA(grad, beta1)
      state v = EMA(square(grad), beta2)
      update = m / (sqrt(v) + eps)
      meta kind = Mat2D   # optional (used for static checks)
    """
    states: List[StateDecl] = []
    update_expr: Optional[Expr] = None
    meta: Dict[str, Any] = {}
    hparams: List[HparamDecl] = []

    for raw in dsl_text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue

        # hparam name = value  [optional: [low, high]]
        # Examples:
        #   hparam lr = 1e-3
        #   hparam lr = 1e-3 [1e-5, 1e-1]
        if line.startswith("hparam "):
            m = re.match(
                r"hparam\s+([A-Za-z_]\w*)\s*=\s*"
                r"([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)"   # default float
                r"(?:\s*\[\s*"                                      # optional [
                r"([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)"    # low
                r"\s*,\s*"
                r"([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)"    # high
                r"\s*\])?",                                         # ] optional end
                line,
            )
            if not m:
                raise ParseError(f"Bad hparam line: {line}")
            name    = m.group(1)
            default = float(m.group(2))
            low     = float(m.group(3)) if m.group(3) is not None else None
            high    = float(m.group(4)) if m.group(4) is not None else None
            hparams.append(HparamDecl(name=name, default=default, low=low, high=high))
            continue

        # meta key = value
        if line.startswith("meta "):
            m = re.match(r"meta\s+([A-Za-z_]\w*)\s*=\s*(.+)$", line)
            if not m:
                raise ParseError(f"Bad meta line: {line}")
            key, val = m.group(1), m.group(2).strip()
            meta[key] = val
            continue

        if line.startswith("state "):
            m = re.match(r"state\s+([A-Za-z_]\w*)\s*=\s*(.+)$", line)
            if not m:
                raise ParseError(f"Bad state decl: {line}")
            name, expr_s = m.group(1), m.group(2).split("#")[0].rstrip()
            lex = Lexer(expr_s)
            expr = parse_expr(lex)
            if lex.peek() is not None:
                raise ParseError(f"Trailing tokens in: {line}")
            states.append(StateDecl(name=name, expr=expr, shape_hint="grad", is_persistent=True))
            continue

        # state_mat NAME = expr  → left Kronecker factor, shape (out_dim, out_dim)
        if line.startswith("state_mat "):
            m = re.match(r"state_mat\s+([A-Za-z_]\w*)\s*=\s*(.+)$", line)
            if not m:
                raise ParseError(f"Bad state_mat decl: {line}")
            name, expr_s = m.group(1), m.group(2).split("#")[0].rstrip()
            lex = Lexer(expr_s)
            expr = parse_expr(lex)
            if lex.peek() is not None:
                raise ParseError(f"Trailing tokens in: {line}")
            states.append(StateDecl(name=name, expr=expr, shape_hint="mat_left", is_persistent=True))
            continue

        # state_row NAME = expr → reduced row state, shape (rows, 1)
        if line.startswith("state_row "):
            m = re.match(r"state_row\s+([A-Za-z_]\w*)\s*=\s*(.+)$", line)
            if not m:
                raise ParseError(f"Bad state_row decl: {line}")
            name, expr_s = m.group(1), m.group(2).split("#")[0].rstrip()
            lex = Lexer(expr_s)
            expr = parse_expr(lex)
            if lex.peek() is not None:
                raise ParseError(f"Trailing tokens in: {line}")
            states.append(StateDecl(name=name, expr=expr, shape_hint="row", is_persistent=True))
            continue

        # state_col NAME = expr → reduced col state, shape (1, cols)
        if line.startswith("state_col "):
            m = re.match(r"state_col\s+([A-Za-z_]\w*)\s*=\s*(.+)$", line)
            if not m:
                raise ParseError(f"Bad state_col decl: {line}")
            name, expr_s = m.group(1), m.group(2).split("#")[0].rstrip()
            lex = Lexer(expr_s)
            expr = parse_expr(lex)
            if lex.peek() is not None:
                raise ParseError(f"Trailing tokens in: {line}")
            states.append(StateDecl(name=name, expr=expr, shape_hint="col", is_persistent=True))
            continue

        # state_block NAME[br, bc] = expr → compressed block-grid state
        if line.startswith("state_block "):
            m = re.match(
                r"state_block\s+([A-Za-z_]\w*)\s*\[\s*([^\],]+)\s*,\s*([^\]]+)\s*\]\s*=\s*(.+)$",
                line,
            )
            if not m:
                raise ParseError(f"Bad state_block decl: {line}")
            name = m.group(1)
            block_rows = m.group(2).strip()
            block_cols = m.group(3).strip()
            expr_s = m.group(4).split("#")[0].rstrip()
            lex = Lexer(expr_s)
            expr = parse_expr(lex)
            if lex.peek() is not None:
                raise ParseError(f"Trailing tokens in: {line}")
            states.append(
                StateDecl(
                    name=name,
                    expr=expr,
                    shape_hint="block",
                    is_persistent=True,
                    block_rows=block_rows,
                    block_cols=block_cols,
                )
            )
            continue

        # state_scalar NAME = expr → per-parameter scalar state
        if line.startswith("state_scalar "):
            m = re.match(r"state_scalar\s+([A-Za-z_]\w*)\s*=\s*(.+)$", line)
            if not m:
                raise ParseError(f"Bad state_scalar decl: {line}")
            name, expr_s = m.group(1), m.group(2).split("#")[0].rstrip()
            lex = Lexer(expr_s)
            expr = parse_expr(lex)
            if lex.peek() is not None:
                raise ParseError(f"Trailing tokens in: {line}")
            states.append(StateDecl(name=name, expr=expr, shape_hint="scalar", is_persistent=True))
            continue

        # global_state_scalar NAME = expr → optimizer-wide scalar state
        if line.startswith("global_state_scalar "):
            m = re.match(r"global_state_scalar\s+([A-Za-z_]\w*)\s*=\s*(.+)$", line)
            if not m:
                raise ParseError(f"Bad global_state_scalar decl: {line}")
            name, expr_s = m.group(1), m.group(2).split("#")[0].rstrip()
            lex = Lexer(expr_s)
            expr = parse_expr(lex)
            if lex.peek() is not None:
                raise ParseError(f"Trailing tokens in: {line}")
            states.append(StateDecl(name=name, expr=expr, shape_hint="global_scalar", is_persistent=True))
            continue

        # state_rmat NAME = expr → right Kronecker factor, shape (in_dim, in_dim)
        if line.startswith("state_rmat "):
            m = re.match(r"state_rmat\s+([A-Za-z_]\w*)\s*=\s*(.+)$", line)
            if not m:
                raise ParseError(f"Bad state_rmat decl: {line}")
            name, expr_s = m.group(1), m.group(2).split("#")[0].rstrip()
            lex = Lexer(expr_s)
            expr = parse_expr(lex)
            if lex.peek() is not None:
                raise ParseError(f"Trailing tokens in: {line}")
            states.append(StateDecl(name=name, expr=expr, shape_hint="mat_right", is_persistent=True))
            continue

        if line.startswith("update"):
            m = re.match(r"update\s*=\s*(.+)$", line)
            if not m:
                raise ParseError(f"Bad update line: {line}")
            expr_s = m.group(1).split("#")[0].rstrip()
            lex = Lexer(expr_s)
            update_expr = parse_expr(lex)
            if lex.peek() is not None:
                raise ParseError(f"Trailing tokens in: {line}")
            continue

        # 裸赋值行：<name> = <expr>（临时中间变量，在每步重新计算，不创建持久缓冲区）
        m = re.match(r"([A-Za-z_]\w*)\s*=\s*(.+)$", line)
        if m:
            name, expr_s = m.group(1), m.group(2)
            # Skip assignments to reserved keywords 'param' and 'update'.
            # LLMs often write "param = param - update" after "update = ...",
            # which is not valid DSL — the training loop applies the update automatically.
            if name in ("param", "update"):
                continue
            # Strip inline comments (e.g. "x = a + b  # comment")
            expr_s = expr_s.split("#")[0].rstrip()
            lex = Lexer(expr_s)
            expr = parse_expr(lex)
            if lex.peek() is not None:
                raise ParseError(f"Trailing tokens in bare assignment: {line}")
            # Bare assignments are non-persistent intermediates (computed fresh each step)
            states.append(StateDecl(name=name, expr=expr, is_persistent=False))
            continue

        raise ParseError(f"Unknown line: {line}")

    if update_expr is None:
        raise ParseError("Missing 'update ='")
    # 自动推断 meta kind = Mat2D：若存在 state_mat/state_rmat 但未声明 meta kind
    if "kind" not in meta and any(
        sd.shape_hint in {"row", "col", "block", "mat_left", "mat_right"} for sd in states
    ):
        meta["kind"] = "Mat2D"
    return Program(states=states, update=update_expr, meta=meta, hparams=hparams)


# =========================
# 4) Type Checking
# =========================

class TypeErrorDSL(Exception):
    pass

@dataclass
class TypeEnv:
    """Maps variable name -> DSLType"""
    vars: Dict[str, DSLType]
    kind_hint: str  # "Vec1D" | "Mat2D" | "Any"

def _tensor_of_kind(kind: str) -> TensorT:
    return TensorT(kind)


def _is_matrix_kind(kind: str) -> bool:
    return kind == "Any" or kind in MATRIX_LIKE_KINDS


def _broadcast_tensor_kinds(k1: str, k2: str) -> Optional[TensorT]:
    if k1 == "Any":
        return _tensor_of_kind(k2)
    if k2 == "Any":
        return _tensor_of_kind(k1)
    if k1 == k2:
        return _tensor_of_kind(k1)
    pair = {k1, k2}
    if pair == {"MatRow", "MatCol"}:
        return T_MAT
    if "Mat2D" in pair and ("MatRow" in pair or "MatCol" in pair):
        return T_MAT
    if _is_matrix_kind(k1) and _is_matrix_kind(k2):
        return T_MAT
    return None


def _transpose_tensor_kind(kind: str) -> TensorT:
    if kind == "MatRow":
        return T_COL
    if kind == "MatCol":
        return T_ROW
    if kind == "MatLeftSquare":
        return T_MATL
    if kind == "MatRightSquare":
        return T_MATR
    return _tensor_of_kind(kind)


def _matmul_tensor_kinds(k1: str, k2: str) -> Optional[TensorT]:
    if k1 == "Any" or k2 == "Any":
        return T_MAT
    if k1 == "Mat2D" and k2 == "Vec1D":
        return T_VEC
    if k1 == "Mat2D" and k2 == "Mat2D":
        return T_MAT
    if k1 == "Mat2D" and k2 == "MatRightSquare":
        return T_MAT
    if k1 == "MatLeftSquare" and k2 == "Mat2D":
        return T_MAT
    if k1 == "MatLeftSquare" and k2 == "MatLeftSquare":
        return T_MATL
    if k1 == "MatRightSquare" and k2 == "MatRightSquare":
        return T_MATR
    if k1 == "MatLeftSquare" and k2 == "MatRow":
        return T_ROW
    if k1 == "MatCol" and k2 == "MatRightSquare":
        return T_COL
    if k1 == "MatRow" and k2 == "MatCol":
        return T_MAT
    return None


def typecheck_expr(e: Expr, env: TypeEnv) -> DSLType:
    if isinstance(e, Var):
        if e.name not in env.vars:
            raise TypeErrorDSL(f"Unknown var '{e.name}'")
        return env.vars[e.name]

    if isinstance(e, Const):
        return SCALAR

    if isinstance(e, UnaryOp):
        t = typecheck_expr(e.x, env)
        if e.op in {"neg", "not"}:
            return t
        raise TypeErrorDSL(f"Unknown unary op {e.op}")

    if isinstance(e, BinOp):
        lt = typecheck_expr(e.left, env)
        rt = typecheck_expr(e.right, env)
        if e.op in {"+", "-", "*", "/", "%", "//"}:
            if isinstance(lt, ScalarT) and isinstance(rt, ScalarT):
                return SCALAR
            if isinstance(lt, ScalarT) and isinstance(rt, TensorT):
                return rt
            if isinstance(rt, ScalarT) and isinstance(lt, TensorT):
                return lt
            if isinstance(lt, TensorT) and isinstance(rt, TensorT):
                out = _broadcast_tensor_kinds(lt.kind, rt.kind)
                if out is not None:
                    return out
                raise TypeErrorDSL(f"Incompatible tensor kinds: {lt} vs {rt}")
            raise TypeErrorDSL(f"Bad operands for {e.op}: {lt}, {rt}")
        if e.op == "^":
            if isinstance(lt, ScalarT) and isinstance(rt, ScalarT):
                return SCALAR
            if isinstance(lt, TensorT):
                return lt
            return rt
        if e.op == "@":
            if isinstance(lt, TensorT) and isinstance(rt, TensorT):
                out = _matmul_tensor_kinds(lt.kind, rt.kind)
                if out is not None:
                    return out
            raise TypeErrorDSL(f"Bad operands for matmul '@': {lt}, {rt}")
        if e.op in {"<", ">", "<=", ">=", "==", "!=", "and", "or"}:
            if isinstance(lt, ScalarT) and isinstance(rt, ScalarT):
                return SCALAR
            if isinstance(lt, TensorT) and isinstance(rt, TensorT):
                out = _broadcast_tensor_kinds(lt.kind, rt.kind)
                if out is not None:
                    return out
                raise TypeErrorDSL(f"Incompatible logical tensor kinds: {lt} vs {rt}")
            if isinstance(lt, TensorT):
                return lt
            if isinstance(rt, TensorT):
                return rt
            return SCALAR
        raise TypeErrorDSL(f"Unknown binop {e.op}")

    if isinstance(e, Call):
        fn = e.fn.lower()
        arg_types = [typecheck_expr(a, env) for a in e.args]

        def expect(n: int):
            if len(arg_types) != n:
                raise TypeErrorDSL(f"{e.fn} expects {n} args, got {len(arg_types)}")

        if fn in {"ema", "momentum"}:
            expect(2)
            if not isinstance(arg_types[0], TensorT) or not isinstance(arg_types[1], ScalarT):
                raise TypeErrorDSL(f"{e.fn}(Tensor, Scalar) required, got {arg_types}")
            return arg_types[0]

        if fn in {"square", "sqrt", "sign", "abs", "exp", "log", "tanh", "relu", "softsign", "rsqrt", "clamp_min", "sigmoid"}:
            if fn == "clamp_min":
                expect(2)
            else:
                expect(1)
            return arg_types[0]

        if fn in {"norm", "rms", "max_val", "min_val"}:
            expect(1)
            if not isinstance(arg_types[0], TensorT):
                raise TypeErrorDSL(f"{e.fn}(Tensor) required")
            return SCALAR

        if fn in {"polar", "newton_schulz"}:
            expect(1)
            t = arg_types[0]
            if not (isinstance(t, TensorT) and _is_matrix_kind(t.kind)):
                raise TypeErrorDSL(f"polar/newton_schulz requires matrix-like tensor, got {t}")
            return t

        if fn in {"nesterov"}:
            expect(3)
            if not isinstance(arg_types[0], TensorT) or not isinstance(arg_types[1], TensorT):
                raise TypeErrorDSL("nesterov(Tensor, Tensor, Scalar) required")
            if not isinstance(arg_types[2], ScalarT):
                raise TypeErrorDSL("nesterov third arg must be Scalar")
            out = _broadcast_tensor_kinds(arg_types[0].kind, arg_types[1].kind)
            return out if out is not None else arg_types[0]

        if fn in {"cossim"}:
            expect(2)
            if not isinstance(arg_types[0], TensorT) or not isinstance(arg_types[1], TensorT):
                raise TypeErrorDSL("cossim(Tensor, Tensor) required")
            return SCALAR

        if fn in {"row_norm", "col_norm", "normalize", "fisher_diag", "sign_agree"}:
            if fn == "sign_agree":
                expect(2)
            elif fn == "fisher_diag":
                expect(2)
            else:
                expect(1)
            if not isinstance(arg_types[0], TensorT):
                raise TypeErrorDSL(f"{e.fn}(Tensor) required")
            if fn == "sign_agree" and not isinstance(arg_types[1], TensorT):
                raise TypeErrorDSL("sign_agree(Tensor, Tensor) required")
            return arg_types[0]

        if fn in {"row_mean", "row_var", "row_rms", "row_max", "row_min"}:
            expect(1)
            t = arg_types[0]
            if not (isinstance(t, TensorT) and _is_matrix_kind(t.kind)):
                raise TypeErrorDSL(f"{e.fn}(matrix-like Tensor) required")
            return T_ROW

        if fn in {"col_mean", "col_var", "col_rms", "col_max", "col_min"}:
            expect(1)
            t = arg_types[0]
            if not (isinstance(t, TensorT) and _is_matrix_kind(t.kind)):
                raise TypeErrorDSL(f"{e.fn}(matrix-like Tensor) required")
            return T_COL

        if fn in {"block_mean", "block_rms", "block_max", "block_min"}:
            expect(3)
            t = arg_types[0]
            if not (isinstance(t, TensorT) and _is_matrix_kind(t.kind)):
                raise TypeErrorDSL(f"{e.fn}(matrix-like Tensor, Scalar, Scalar) required")
            if not isinstance(arg_types[1], ScalarT) or not isinstance(arg_types[2], ScalarT):
                raise TypeErrorDSL(f"{e.fn} block sizes must be Scalar")
            return t

        if fn in {"block_cossim"}:
            expect(4)
            tx, ty = arg_types[0], arg_types[1]
            if not (isinstance(tx, TensorT) and _is_matrix_kind(tx.kind)):
                raise TypeErrorDSL("block_cossim first arg must be matrix-like Tensor")
            if not (isinstance(ty, TensorT) and _is_matrix_kind(ty.kind)):
                raise TypeErrorDSL("block_cossim second arg must be matrix-like Tensor")
            if not isinstance(arg_types[2], ScalarT) or not isinstance(arg_types[3], ScalarT):
                raise TypeErrorDSL("block_cossim block sizes must be Scalar")
            out = _broadcast_tensor_kinds(tx.kind, ty.kind)
            return out if out is not None else tx

        if fn in {"block_mask"}:
            expect(4)
            ref_t = arg_types[0]
            prob_t = arg_types[1]
            if not (isinstance(ref_t, TensorT) and _is_matrix_kind(ref_t.kind)):
                raise TypeErrorDSL("block_mask first arg must be matrix-like Tensor reference")
            if not isinstance(prob_t, (ScalarT, TensorT)):
                raise TypeErrorDSL("block_mask probability must be Scalar or Tensor")
            if isinstance(prob_t, TensorT) and not _is_matrix_kind(prob_t.kind):
                raise TypeErrorDSL("block_mask tensor probability must be matrix-like")
            if not isinstance(arg_types[2], ScalarT) or not isinstance(arg_types[3], ScalarT):
                raise TypeErrorDSL("block_mask block sizes must be Scalar")
            return ref_t

        if fn in {"low_rank", "project_rank", "sketch", "project_fro"}:
            expect(2)
            if not isinstance(arg_types[0], TensorT):
                raise TypeErrorDSL(f"{e.fn}(Tensor, Scalar) required")
            if not isinstance(arg_types[1], ScalarT):
                raise TypeErrorDSL(f"{e.fn} second arg must be Scalar")
            return arg_types[0]

        if fn in {"project_psd"}:
            expect(1)
            t = arg_types[0]
            if not (isinstance(t, TensorT) and _is_matrix_kind(t.kind)):
                raise TypeErrorDSL(f"{e.fn}(matrix-like Tensor) required")
            if t.kind == "MatLeftSquare":
                return T_MATL
            if t.kind == "MatRightSquare":
                return T_MATR
            return T_MAT

        if fn in {"triu", "tril"}:
            expect(1)
            t = arg_types[0]
            if not (isinstance(t, TensorT) and _is_matrix_kind(t.kind)):
                raise TypeErrorDSL(f"{e.fn}(matrix-like Tensor) required")
            return t

        if fn in {"trace"}:
            expect(1)
            t = arg_types[0]
            if not (isinstance(t, TensorT) and _is_matrix_kind(t.kind)):
                raise TypeErrorDSL(f"{e.fn}(matrix-like Tensor) required")
            return SCALAR

        if fn in {"sym"}:
            expect(1)
            t = arg_types[0]
            if not (isinstance(t, TensorT) and _is_matrix_kind(t.kind)):
                raise TypeErrorDSL(f"sym requires matrix-like tensor, got {t}")
            return t

        if fn in {"t", "transpose"}:
            expect(1)
            t = arg_types[0]
            if not (isinstance(t, TensorT) and _is_matrix_kind(t.kind)):
                raise TypeErrorDSL(f"T/transpose requires matrix-like tensor, got {t}")
            return _transpose_tensor_kind(t.kind)

        if fn in {"block_inv_sqrt", "inv_sqrt"}:
            expect(1)
            t = arg_types[0]
            if not (isinstance(t, TensorT) and _is_matrix_kind(t.kind)):
                raise TypeErrorDSL(f"block_inv_sqrt requires matrix-like tensor, got {t}")
            if t.kind == "MatLeftSquare":
                return T_MATL
            if t.kind == "MatRightSquare":
                return T_MATR
            return T_MAT

        if fn in {"outer"}:
            expect(2)
            return T_MAT

        if fn in {"diag"}:
            expect(1)
            t = arg_types[0]
            if isinstance(t, TensorT):
                if t.kind in {"Mat2D", "MatLeftSquare", "MatRightSquare"}:
                    return T_VEC
                if t.kind == "Vec1D":
                    return T_MAT
                return T_ANY
            raise TypeErrorDSL("diag(Tensor) required")

        if fn in {"reshape_mat"}:
            expect(1)
            if not isinstance(arg_types[0], TensorT):
                raise TypeErrorDSL("reshape_mat(Tensor) required")
            return T_MAT

        if fn in {"clip", "clamp"}:
            if fn == "clip" and len(arg_types) in {2, 3}:
                return arg_types[0]
            if fn == "clamp" and len(arg_types) == 3:
                return arg_types[0]
            raise TypeErrorDSL(f"{e.fn} expects {2 if fn == 'clip' else 3} or compatible args")

        if fn == "where":
            expect(3)
            ta, tb = arg_types[1], arg_types[2]
            if isinstance(ta, TensorT) or isinstance(tb, TensorT):
                if isinstance(ta, TensorT) and isinstance(tb, TensorT):
                    out = _broadcast_tensor_kinds(ta.kind, tb.kind)
                    if out is None:
                        raise TypeErrorDSL(f"where branch kinds incompatible: {ta} vs {tb}")
                    return out
                return ta if isinstance(ta, TensorT) else tb
            return SCALAR

        if fn in {"atan2"}:
            expect(2)
            return arg_types[0]

        if fn in {"grad_snr"}:
            expect(3)
            if not isinstance(arg_types[0], TensorT):
                raise TypeErrorDSL("grad_snr: first arg must be Tensor")
            return arg_types[0]

        if fn in {"ema_debias"}:
            expect(3)
            return arg_types[0]

        raise TypeErrorDSL(f"Unknown function '{e.fn}'")

    raise TypeErrorDSL(f"Unknown expr node: {e}")


def typecheck_program(p: Program, kind_hint: str = "Any") -> None:
    """
    kind_hint: "Vec1D" or "Mat2D" or "Any" can be used to constrain ops.
    Required vars present at runtime:
      - grad : Tensor[kind_hint]
      - param: Tensor[kind_hint]
      - hyperparams: lr, beta1, beta2, eps, wd ... as Scalar
    """
    env = TypeEnv(vars={}, kind_hint=kind_hint)
    env.vars["grad"] = TensorT(kind_hint)
    env.vars["param"] = TensorT(kind_hint)
    for h in ["lr", "beta1", "beta2", "eps", "wd", "gamma", "ns_steps"]:
        env.vars[h] = SCALAR
    env.vars["step"] = SCALAR
    env.vars["warmup"] = SCALAR
    env.vars["p_rows"] = SCALAR
    env.vars["p_cols"] = SCALAR
    env.vars["p_ndim"] = SCALAR
    env.vars["p_numel"] = SCALAR
    env.vars["global_gnorm"] = SCALAR
    for hd in p.hparams:
        env.vars[hd.name] = SCALAR

    state_type_map = {
        "grad": TensorT(kind_hint),
        "scalar": SCALAR,
        "global_scalar": SCALAR,
        "row": T_ROW,
        "col": T_COL,
        "block": TensorT(kind_hint),
        "mat_left": T_MATL,
        "mat_right": T_MATR,
    }

    for sd in p.states:
        if sd.name not in env.vars:
            env.vars[sd.name] = state_type_map[sd.shape_hint]

    for sd in p.states:
        t = typecheck_expr(sd.expr, env)
        if sd.is_persistent:
            if sd.shape_hint in {"scalar", "global_scalar"}:
                if not isinstance(t, ScalarT):
                    raise TypeErrorDSL(f"State '{sd.name}' must be Scalar, got {t}")
            elif sd.shape_hint == "block":
                if not (isinstance(t, TensorT) and _is_matrix_kind(t.kind)):
                    raise TypeErrorDSL(f"Block state '{sd.name}' must be matrix-like Tensor, got {t}")
            elif not isinstance(t, TensorT):
                raise TypeErrorDSL(f"State '{sd.name}' must be Tensor, got {t}")
        env.vars[sd.name] = t

    ut = typecheck_expr(p.update, env)
    if not isinstance(ut, TensorT):
        raise TypeErrorDSL(f"Update must be Tensor, got {ut}")


# =========================
# 5) IR (SSA-like) + Lowering
# =========================

@dataclass
class IRInstr:
    op: str
    out: str
    args: List[str]

@dataclass
class IRProgram:
    states: List[str]               # local persistent state names (per-parameter)
    init_states: List[str]          # gradient-shaped states (zeros_like(p))
    scalar_states: List[str]        # per-parameter scalar states
    global_scalar_states: List[str] # optimizer-wide scalar states
    row_states: List[str]           # reduced row states (rows × 1)
    col_states: List[str]           # reduced col states (1 × cols)
    block_states: List[Tuple[str, str, str]]  # (name, block_rows, block_cols)
    mat_left_states: List[str]      # square matrix states (out_dim × out_dim)
    mat_right_states: List[str]     # square matrix states (in_dim  × in_dim)
    instrs: List[IRInstr]           # SSA ops
    update_var: str                 # final var name
    hparams: List[HparamDecl] = None

    def __post_init__(self):
        if self.hparams is None:
            self.hparams = []


class Lowerer:
    def __init__(self):
        self.tmp_id = 0
        self.instrs: List[IRInstr] = []
        self.env: Dict[int, str] = {}

    def new_tmp(self) -> str:
        self.tmp_id += 1
        return f"t{self.tmp_id}"

    def emit(self, op: str, args: List[str]) -> str:
        out = self.new_tmp()
        self.instrs.append(IRInstr(op=op, out=out, args=args))
        return out

    def lower(self, e: Expr) -> str:
        key = id(e)
        if key in self.env:
            return self.env[key]

        if isinstance(e, Var):
            self.env[key] = e.name
            return e.name
        if isinstance(e, Const):
            v = self.emit("const", [repr(e.value)])
            self.env[key] = v
            return v
        if isinstance(e, UnaryOp):
            x = self.lower(e.x)
            opmap = {"neg": "neg", "not": "logical_not"}
            if e.op not in opmap:
                raise ValueError(f"Cannot lower unary op: {e.op}")
            v = self.emit(opmap[e.op], [x])
            self.env[key] = v
            return v
        if isinstance(e, BinOp):
            a = self.lower(e.left)
            b = self.lower(e.right)
            opmap = {
                "+": "add", "-": "sub", "*": "mul", "/": "div",
                "//": "floordiv", "%": "mod", "@": "matmul", "^": "pow",
                "<": "lt", ">": "gt", "<=": "le", ">=": "ge",
                "==": "eq", "!=": "ne", "and": "logical_and", "or": "logical_or",
            }
            v = self.emit(opmap[e.op], [a, b])
            self.env[key] = v
            return v
        if isinstance(e, Call):
            args = [self.lower(a) for a in e.args]
            v = self.emit(e.fn.lower(), args)
            self.env[key] = v
            return v

        raise ValueError(f"Cannot lower expr: {e}")

    def lower_program(self, p: Program) -> IRProgram:
        self.tmp_id = 0
        self.instrs = []
        self.env = {}

        state_names = [sd.name for sd in p.states if sd.is_persistent and sd.shape_hint != "global_scalar"]
        init_states = [sd.name for sd in p.states if sd.is_persistent and sd.shape_hint == "grad"]
        scalar_states = [sd.name for sd in p.states if sd.is_persistent and sd.shape_hint == "scalar"]
        global_scalar_states = [sd.name for sd in p.states if sd.is_persistent and sd.shape_hint == "global_scalar"]
        row_states = [sd.name for sd in p.states if sd.is_persistent and sd.shape_hint == "row"]
        col_states = [sd.name for sd in p.states if sd.is_persistent and sd.shape_hint == "col"]
        block_states = [
            (sd.name, sd.block_rows, sd.block_cols)
            for sd in p.states
            if sd.is_persistent and sd.shape_hint == "block"
        ]
        mat_left_states = [sd.name for sd in p.states if sd.is_persistent and sd.shape_hint == "mat_left"]
        mat_right_states = [sd.name for sd in p.states if sd.is_persistent and sd.shape_hint == "mat_right"]

        for sd in p.states:
            rhs = self.lower(sd.expr)
            if sd.is_persistent:
                if sd.shape_hint == "block":
                    self.instrs.append(IRInstr(op="store_block_state", out=sd.name, args=[rhs, sd.block_rows, sd.block_cols]))
                else:
                    self.instrs.append(IRInstr(op="store_state", out=sd.name, args=[rhs]))
            else:
                self.instrs.append(IRInstr(op="assign", out=sd.name, args=[rhs]))

        upd = self.lower(p.update)
        return IRProgram(
            states=state_names,
            init_states=init_states,
            scalar_states=scalar_states,
            global_scalar_states=global_scalar_states,
            row_states=row_states,
            col_states=col_states,
            block_states=block_states,
            mat_left_states=mat_left_states,
            mat_right_states=mat_right_states,
            instrs=self.instrs,
            update_var=upd,
            hparams=list(p.hparams),
        )


# =========================
# 6) PyTorch Codegen (eager)
# =========================

def _indent(s: str, n: int = 4) -> str:
    pad = " " * n
    return "\n".join(pad + line if line.strip() else line for line in s.splitlines())

def _find_ema_beta(expr: Expr, state_name: str) -> Optional[str]:
    """
    检测 expr 中是否含有 EMA 模式：beta_var * state_name + (1-beta_var) * x
    若找到，返回 beta 变量名（如 'beta1'、'beta2'），否则返回 None。
    策略：递归查找 BinOp('*', Var(beta_var), Var(state_name)) 子树。
    """
    if isinstance(expr, BinOp) and expr.op == "*":
        if isinstance(expr.left, Var) and isinstance(expr.right, Var):
            if expr.right.name == state_name and expr.left.name.startswith("beta"):
                return expr.left.name
            if expr.left.name == state_name and expr.right.name.startswith("beta"):
                return expr.right.name
        beta = _find_ema_beta(expr.left, state_name)
        if beta:
            return beta
        beta = _find_ema_beta(expr.right, state_name)
        if beta:
            return beta
    if isinstance(expr, BinOp):
        beta = _find_ema_beta(expr.left, state_name)
        if beta:
            return beta
        beta = _find_ema_beta(expr.right, state_name)
        if beta:
            return beta
    if isinstance(expr, UnaryOp):
        return _find_ema_beta(expr.x, state_name)
    if isinstance(expr, Call):
        for a in expr.args:
            beta = _find_ema_beta(a, state_name)
            if beta:
                return beta
    return None


def _expr_contains_var(expr: Expr, var_name: str) -> bool:
    """检查表达式是否引用了某个变量。"""
    if isinstance(expr, Var):
        return expr.name == var_name
    if isinstance(expr, BinOp):
        return _expr_contains_var(expr.left, var_name) or _expr_contains_var(expr.right, var_name)
    if isinstance(expr, UnaryOp):
        return _expr_contains_var(expr.x, var_name)
    if isinstance(expr, Call):
        return any(_expr_contains_var(a, var_name) for a in expr.args)
    return False


def _meta_bool(meta: Dict[str, Any], key: str, default: bool) -> bool:
    if key not in meta:
        return default
    val = str(meta[key]).strip().lower()
    if val in {"1", "true", "yes", "on"}:
        return True
    if val in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"meta {key} expects bool, got {meta[key]!r}")


def _meta_float(meta: Dict[str, Any], key: str, default: float) -> float:
    if key not in meta:
        return default
    return float(str(meta[key]).strip())


def _meta_str(meta: Dict[str, Any], key: str, default: str) -> str:
    if key not in meta:
        return default
    return str(meta[key]).strip()


def _dtype_expr_from_spec(spec: str) -> str:
    token = spec.strip().lower()
    mapping = {
        "param": "p.dtype",
        "float32": "torch.float32",
        "fp32": "torch.float32",
        "float": "torch.float32",
        "bfloat16": "torch.bfloat16",
        "bf16": "torch.bfloat16",
        "float16": "torch.float16",
        "fp16": "torch.float16",
    }
    if token not in mapping:
        raise ValueError(f"Unsupported state dtype spec: {spec!r}")
    return mapping[token]


def _tensor_init_expr(shape_expr: str, init_spec: str, dtype_expr: str, *, eye: bool = False, scale: float = 1.0) -> str:
    spec = init_spec.strip().lower()
    if eye:
        if spec == "eye":
            base = f"torch.eye({shape_expr}, device=p.device, dtype={dtype_expr})"
            if scale != 1.0:
                base = f"({base} * {scale!r})"
            return base
        if spec == "zeros":
            return f"torch.zeros(({shape_expr}, {shape_expr}), device=p.device, dtype={dtype_expr})"
        if spec == "ones":
            return f"torch.ones(({shape_expr}, {shape_expr}), device=p.device, dtype={dtype_expr})"
    else:
        if spec == "zeros":
            return f"torch.zeros({shape_expr}, device=p.device, dtype={dtype_expr})"
        if spec == "ones":
            return f"torch.ones({shape_expr}, device=p.device, dtype={dtype_expr})"
    try:
        val = float(init_spec)
    except ValueError as e:
        raise ValueError(f"Unsupported state init spec: {init_spec!r}") from e
    return f"torch.full({shape_expr}, {val!r}, device=p.device, dtype={dtype_expr})"


def _like_init_expr(base_expr: str, init_spec: str, dtype_expr: str) -> str:
    spec = init_spec.strip().lower()
    if spec == "zeros":
        return f"torch.zeros_like({base_expr}, dtype={dtype_expr})"
    if spec == "ones":
        return f"torch.ones_like({base_expr}, dtype={dtype_expr})"
    try:
        val = float(init_spec)
    except ValueError as e:
        raise ValueError(f"Unsupported state init spec: {init_spec!r}") from e
    return f"torch.full_like({base_expr}, {val!r}, dtype={dtype_expr})"


def _scalar_init_expr(init_spec: str, dtype_expr: str) -> str:
    spec = init_spec.strip()
    try:
        val = float(spec)
    except ValueError as e:
        raise ValueError(f"Unsupported scalar state init spec: {init_spec!r}") from e
    return f"torch.tensor({val!r}, device=p.device, dtype={dtype_expr})"


def generate_torch_optimizer_code(
    class_name: str,
    ir: IRProgram,
    defaults: Dict[str, Any],
    program: Optional["Program"] = None,
    kind_hint: str = "Any",
) -> str:
    """
    Generate Python code for a torch.optim.Optimizer subclass.
    We assume variables:
      - grad: p.grad
      - param: p
      - state dict keys include state names
      - hyperparams in group dict
    If `program` is provided, EMA states are detected and bias correction is injected.
    If kind_hint == "Mat2D", a guard is added to skip non-2D parameters.
    """

    ema_states: Dict[str, str] = {}
    if program is not None:
        for sd in program.states:
            if _expr_contains_var(sd.expr, sd.name):
                beta = _find_ema_beta(sd.expr, sd.name)
                if beta:
                    ema_states[sd.name] = beta

    meta = dict(program.meta) if program is not None else {}
    enable_bias_correction = _meta_bool(meta, "bias_correction", True)
    enable_decoupled_wd = _meta_bool(meta, "decoupled_wd", True)
    enable_sanitize_update = _meta_bool(meta, "sanitize_update", True)
    enable_clip_update_rms = _meta_bool(meta, "clip_update_rms", True)
    max_update_rms = _meta_float(meta, "max_update_rms", 1.0)
    mask_seed = int(_meta_float(meta, "mask_seed", 0.0))
    block_mask_granularity = _meta_str(meta, "block_mask_granularity", "block").lower()
    if block_mask_granularity not in {"block", "module"}:
        raise ValueError(
            "meta block_mask_granularity expects 'block' or 'module', "
            f"got {block_mask_granularity!r}"
        )

    grad_state_init = _meta_str(meta, "grad_state_init", "zeros")
    scalar_state_init = _meta_str(meta, "scalar_state_init", "0.0")
    global_scalar_state_init = _meta_str(meta, "global_scalar_state_init", "0.0")
    row_state_init = _meta_str(meta, "row_state_init", "zeros")
    col_state_init = _meta_str(meta, "col_state_init", "zeros")
    mat_left_state_init = _meta_str(meta, "mat_left_state_init", "eye")
    mat_right_state_init = _meta_str(meta, "mat_right_state_init", "eye")
    block_state_init = _meta_str(meta, "block_state_init", "zeros")
    mat_state_scale = _meta_float(meta, "mat_state_scale", 1e-4)

    grad_state_dtype = _dtype_expr_from_spec(_meta_str(meta, "grad_state_dtype", "param"))
    scalar_state_dtype = _dtype_expr_from_spec(_meta_str(meta, "scalar_state_dtype", "param"))
    global_scalar_state_dtype = _dtype_expr_from_spec(_meta_str(meta, "global_scalar_state_dtype", "param"))
    row_state_dtype = _dtype_expr_from_spec(_meta_str(meta, "row_state_dtype", "param"))
    col_state_dtype = _dtype_expr_from_spec(_meta_str(meta, "col_state_dtype", "param"))
    block_state_dtype = _dtype_expr_from_spec(_meta_str(meta, "block_state_dtype", "param"))
    mat_left_state_dtype = _dtype_expr_from_spec(_meta_str(meta, "mat_left_state_dtype", "param"))
    mat_right_state_dtype = _dtype_expr_from_spec(_meta_str(meta, "mat_right_state_dtype", "param"))

    hparam_default_map: Dict[str, float] = {hd.name: hd.default for hd in ir.hparams}

    def _size_token_code(token: str) -> str:
        token = str(token).strip()
        try:
            float(token)
            return token
        except ValueError:
            pass
        if token in hparam_default_map:
            return f"group.get({token!r}, {hparam_default_map[token]!r})"
        std_defaults = {
            "lr": defaults.get("lr", 3e-4),
            "beta1": defaults.get("beta1", 0.9),
            "beta2": defaults.get("beta2", 0.999),
            "eps": defaults.get("eps", 1e-8),
            "wd": defaults.get("wd", 0.0),
            "gamma": defaults.get("gamma", 0.01),
            "ns_steps": defaults.get("ns_steps", 5),
            "warmup": defaults.get("warmup", 0),
        }
        if token in std_defaults:
            return f"group.get({token!r}, {std_defaults[token]!r})"
        raise ValueError(f"Unsupported state_block size token: {token!r}")

    block_state_specs = {name: (_size_token_code(br), _size_token_code(bc)) for name, br, bc in ir.block_states}

    def op_to_code(instr: IRInstr) -> str:
        out = instr.out
        a = instr.args

        if instr.op == "const":
            return f"{out} = {a[0]}"
        if instr.op == "neg":
            return f"{out} = -({a[0]})"
        if instr.op == "logical_not":
            return f"{out} = self.__class__._logical_not({a[0]})"
        if instr.op == "add":
            return f"{out} = {a[0]} + {a[1]}"
        if instr.op == "sub":
            return f"{out} = {a[0]} - {a[1]}"
        if instr.op == "mul":
            return f"{out} = {a[0]} * {a[1]}"
        if instr.op == "div":
            return f"{out} = {a[0]} / ({a[1]})"
        if instr.op == "floordiv":
            return f"{out} = self.__class__._floordiv({a[0]}, {a[1]})"
        if instr.op == "mod":
            return f"{out} = self.__class__._modulo({a[0]}, {a[1]})"
        if instr.op == "matmul":
            return f"{out} = {a[0]} @ {a[1]}"
        if instr.op == "pow":
            return f"{out} = ({a[0]}) ** ({a[1]})"
        if instr.op == "logical_and":
            return f"{out} = self.__class__._logical_and({a[0]}, {a[1]})"
        if instr.op == "logical_or":
            return f"{out} = self.__class__._logical_or({a[0]}, {a[1]})"

        if instr.op == "square":
            return f"{out} = {a[0]} * {a[0]}"
        if instr.op == "sqrt":
            return f"{out} = ({a[0]}).sqrt() if isinstance({a[0]}, torch.Tensor) else ({a[0]}) ** 0.5"
        if instr.op == "sign":
            return f"{out} = ({a[0]}).sign() if isinstance({a[0]}, torch.Tensor) else (1.0 if {a[0]} > 0 else (-1.0 if {a[0]} < 0 else 0.0))"
        if instr.op == "sigmoid":
            return f"{out} = self.__class__._sigmoid_like({a[0]})"
        if instr.op == "norm":
            return f"{out} = ({a[0]}).norm()"
        if instr.op in {"ema", "momentum"}:
            return "raise NotImplementedError('Pure ema() in expressions not supported; use state decls')"
        if instr.op == "store_state":
            return f"{out}.copy_(torch.as_tensor({a[0]}, device={out}.device, dtype={out}.dtype))"
        if instr.op == "store_block_state":
            br_code, bc_code = block_state_specs[out]
            return (
                f"state[{out!r}].copy_(self.__class__._block_state_compress({a[0]}, state[{out!r}].shape, {br_code}, {bc_code}).to(state[{out!r}].dtype)); "
                f"{out} = self.__class__._block_state_expand(state[{out!r}], p.shape, {br_code}, {bc_code})"
            )
        if instr.op == "assign":
            return f"{out} = {a[0]}"

        if instr.op in {"polar", "newton_schulz"}:
            return (
                f"{out} = self.__class__._newton_schulz5("
                f"{a[0]}.reshape({a[0]}.shape[0], -1) if {a[0]}.ndim > 2 else {a[0]}, steps=ns_steps)"
            )
        if instr.op == "nesterov":
            return f"{out} = ({a[2]}) * {a[0]} + (1.0 - ({a[2]})) * {a[1]}"
        if instr.op == "cossim":
            return f"{out} = self.__class__._cosine_similarity({a[0]}, {a[1]})"
        if instr.op == "row_norm":
            return f"{out} = {a[0]} / ({a[0]}.norm(dim=-1, keepdim=True) + 1e-8)"
        if instr.op == "col_norm":
            return f"{out} = {a[0]} / ({a[0]}.norm(dim=0, keepdim=True) + 1e-8)"
        if instr.op == "row_mean":
            return f"{out} = {a[0]}.mean(dim=-1, keepdim=True)"
        if instr.op == "col_mean":
            return f"{out} = {a[0]}.mean(dim=0, keepdim=True)"
        if instr.op == "row_var":
            return f"{out} = {a[0]}.var(dim=-1, keepdim=True, unbiased=False)"
        if instr.op == "col_var":
            return f"{out} = {a[0]}.var(dim=0, keepdim=True, unbiased=False)"
        if instr.op == "row_rms":
            return f"{out} = {a[0]}.pow(2).mean(dim=-1, keepdim=True).sqrt()"
        if instr.op == "col_rms":
            return f"{out} = {a[0]}.pow(2).mean(dim=0, keepdim=True).sqrt()"
        if instr.op == "row_max":
            return f"{out} = {a[0]}.amax(dim=-1, keepdim=True)"
        if instr.op == "col_max":
            return f"{out} = {a[0]}.amax(dim=0, keepdim=True)"
        if instr.op == "row_min":
            return f"{out} = {a[0]}.amin(dim=-1, keepdim=True)"
        if instr.op == "col_min":
            return f"{out} = {a[0]}.amin(dim=0, keepdim=True)"
        if instr.op == "block_mean":
            return f'{out} = self.__class__._block_reduce_broadcast({a[0]}, {a[1]}, {a[2]}, mode="mean")'
        if instr.op == "block_rms":
            return f'{out} = self.__class__._block_reduce_broadcast({a[0]}, {a[1]}, {a[2]}, mode="rms")'
        if instr.op == "block_max":
            return f'{out} = self.__class__._block_reduce_broadcast({a[0]}, {a[1]}, {a[2]}, mode="max")'
        if instr.op == "block_min":
            return f'{out} = self.__class__._block_reduce_broadcast({a[0]}, {a[1]}, {a[2]}, mode="min")'
        if instr.op == "block_cossim":
            return f"{out} = self.__class__._block_cossim_broadcast({a[0]}, {a[1]}, {a[2]}, {a[3]})"
        if instr.op == "block_mask":
            return f"{out} = self._block_mask_broadcast({a[0]}, {a[1]}, {a[2]}, {a[3]}, state, param_index)"
        if instr.op == "sym":
            return f"{out} = ({a[0]} + {a[0]}.T) * 0.5"
        if instr.op in {"t", "transpose"}:
            return f"{out} = {a[0]}.T"
        if instr.op in {"block_inv_sqrt", "inv_sqrt"}:
            return f"{out} = self.__class__._block_inv_sqrt({a[0]})"
        if instr.op in {"low_rank", "project_rank"}:
            return f"{out} = self.__class__._low_rank_approx({a[0]}, {a[1]})"
        if instr.op == "sketch":
            return f"{out} = self.__class__._sketch_approx({a[0]}, {a[1]})"
        if instr.op == "project_fro":
            return f"{out} = self.__class__._project_fro({a[0]}, {a[1]})"
        if instr.op == "project_psd":
            return f"{out} = self.__class__._project_psd({a[0]})"
        if instr.op == "triu":
            return f"{out} = torch.triu({a[0]})"
        if instr.op == "tril":
            return f"{out} = torch.tril({a[0]})"
        if instr.op == "trace":
            return f"{out} = torch.trace({a[0]})"
        if instr.op == "outer":
            return f"{out} = torch.outer({a[0]}.flatten(), {a[1]}.flatten())"
        if instr.op == "diag":
            return f"{out} = torch.diag({a[0]})"
        if instr.op == "reshape_mat":
            return f"{out} = ({a[0]}.reshape({a[0]}.shape[0], -1) if {a[0]}.ndim > 1 else {a[0]}.unsqueeze(0))"
        if instr.op == "clip":
            if len(a) == 2:
                return f"{out} = ({a[0]}).clamp(-abs({a[1]}), abs({a[1]})) if isinstance({a[0]}, torch.Tensor) else max(-abs({a[1]}), min(abs({a[1]}), {a[0]}))"
            return f"{out} = ({a[0]}).clamp(min={a[1]}, max={a[2]}) if isinstance({a[0]}, torch.Tensor) else max({a[1]}, min({a[2]}, {a[0]}))"
        if instr.op == "clamp_min":
            return f"{out} = {a[0]}.clamp(min={a[1]})"
        if instr.op == "abs":
            return f"{out} = {a[0]}.abs()"
        if instr.op == "exp":
            return f"{out} = {a[0]}.exp()"
        if instr.op == "log":
            return f"{out} = ({a[0]}.abs() + 1e-8).log()"
        if instr.op == "tanh":
            return f"{out} = {a[0]}.tanh()"
        if instr.op == "relu":
            return f"{out} = {a[0]}.clamp(min=0)"
        if instr.op in {"lt", "gt", "le", "ge", "eq", "ne"}:
            sym = {"lt": "<", "gt": ">", "le": "<=", "ge": ">=", "eq": "==", "ne": "!="}[instr.op]
            return f"{out} = {a[0]} {sym} {a[1]}"
        if instr.op == "where":
            return (
                f"_w_cond = {a[0]}; "
                f"{out} = ({a[1]} if _w_cond else {a[2]}) "
                f"if not isinstance(_w_cond, torch.Tensor) "
                f"else self.__class__._where(_w_cond, {a[1]}, {a[2]})"
            )
        if instr.op == "clamp":
            return f"{out} = {a[0]}.clamp(min={a[1]}, max={a[2]}) if isinstance({a[0]}, torch.Tensor) else max({a[1]}, min({a[2]}, {a[0]}))"
        if instr.op == "softsign":
            return f"{out} = {a[0]} / (1.0 + ({a[0]}).abs()) if isinstance({a[0]}, torch.Tensor) else {a[0]} / (1.0 + abs({a[0]}))"
        if instr.op == "rsqrt":
            return f"{out} = 1.0 / (({a[0]}).sqrt() + 1e-8) if isinstance({a[0]}, torch.Tensor) else 1.0 / ({a[0]} ** 0.5 + 1e-8)"
        if instr.op == "normalize":
            return f"{out} = {a[0]} / ({a[0]}.norm() + 1e-8)"
        if instr.op == "atan2":
            return f"{out} = torch.atan2(torch.as_tensor({a[0]}, dtype=grad.dtype, device=grad.device), torch.as_tensor({a[1]}, dtype=grad.dtype, device=grad.device))"
        if instr.op == "grad_snr":
            return f"_snr_var = ({a[1]} - {a[0]} * {a[0]}).clamp(min=0); {out} = {a[0]}.abs() / (_snr_var.sqrt() + {a[2]})"
        if instr.op == "fisher_diag":
            return f"{out} = 1.0 / ({a[0]}.clamp(min=0) + {a[1]})"
        if instr.op == "sign_agree":
            return f"{out} = ({a[0]}.sign() == {a[1]}.sign()).to({a[0]}.dtype)"
        if instr.op == "ema_debias":
            return f"{out} = {a[0]} / (1.0 - ({a[1]}) ** ({a[2]}) + 1e-12)"
        if instr.op == "rms":
            return f"{out} = {a[0]}.pow(2).mean().sqrt()"
        if instr.op == "max_val":
            return f"{out} = {a[0]}.max()"
        if instr.op == "min_val":
            return f"{out} = {a[0]}.min()"
        raise NotImplementedError(f"Unknown IR op: {instr.op}")

    _is_mat2d = (
        kind_hint == "Mat2D" or bool(ir.row_states) or bool(ir.col_states) or bool(ir.block_states)
        or bool(ir.mat_left_states) or bool(ir.mat_right_states)
    )
    if _is_mat2d:
        _ndim_guard_lines = [
            "# Mat2D optimizer: skip 1-D params (bias/norm) with simple SGD fallback",
            "if p.ndim < 2:",
            "    lr_fb = group['lr']",
            "    wd_fb = group.get('wd', 0.0)",
        ]
        if enable_decoupled_wd:
            _ndim_guard_lines.append("    if wd_fb != 0.0: p.mul_(1.0 - lr_fb * wd_fb)")
        _ndim_guard_lines.extend([
            "    p.add_(p.grad, alpha=-lr_fb)",
            "    continue",
        ])
        ndim_guard_str = _indent("\n".join(_ndim_guard_lines), 16)
    else:
        ndim_guard_str = ""

    init_lines = []
    for s in ir.init_states:
        init_lines.append(f"if '{s}' not in state: state['{s}'] = {_like_init_expr('p', grad_state_init, grad_state_dtype)}")
    for s in ir.scalar_states:
        init_lines.append(f"if '{s}' not in state: state['{s}'] = {_scalar_init_expr(scalar_state_init, scalar_state_dtype)}")
    for s in ir.row_states:
        init_lines.append(f"if '{s}' not in state: state['{s}'] = {_tensor_init_expr('(p.shape[0], 1)', row_state_init, row_state_dtype)}")
    for s in ir.col_states:
        init_lines.append(f"if '{s}' not in state: state['{s}'] = {_tensor_init_expr('(1, p.shape[-1])', col_state_init, col_state_dtype)}")
    for s, br, bc in ir.block_states:
        br_code, bc_code = block_state_specs[s]
        init_lines.append(
            f"if '{s}' not in state: state['{s}'] = {_tensor_init_expr(f'self.__class__._block_state_shape(p, {br_code}, {bc_code})', block_state_init, block_state_dtype)}"
        )
    for s in ir.mat_left_states:
        init_lines.append(f"if '{s}' not in state: state['{s}'] = {_tensor_init_expr('p.shape[0]', mat_left_state_init, mat_left_state_dtype, eye=True, scale=mat_state_scale)}")
    for s in ir.mat_right_states:
        init_lines.append(f"if '{s}' not in state: state['{s}'] = {_tensor_init_expr('p.shape[-1]', mat_right_state_init, mat_right_state_dtype, eye=True, scale=mat_state_scale)}")
    for s in ir.global_scalar_states:
        init_lines.append(f"if '{s}' not in global_state: global_state['{s}'] = {_scalar_init_expr(global_scalar_state_init, global_scalar_state_dtype)}")
    init_lines.append("if 'step' not in state: state['step'] = 0")

    bind_state = [f"{s} = state['{s}']" for s in ir.states]
    for s, _, _ in ir.block_states:
        br_code, bc_code = block_state_specs[s]
        bind_state = [line for line in bind_state if line != f"{s} = state['{s}']"]
        bind_state.append(f"{s} = self.__class__._block_state_expand(state['{s}'], p.shape, {br_code}, {bc_code})")
    bind_global_state = [f"{s} = global_state['{s}']" for s in ir.global_scalar_states]

    ir_lines: List[str] = []
    ir_lines.append("grad = p.grad")
    ir_lines.append("param = p")
    ir_lines.append("lr = group['lr']")
    ir_lines.append("beta1 = group.get('beta1', 0.9)")
    ir_lines.append("beta2 = group.get('beta2', 0.999)")
    ir_lines.append("eps = group.get('eps', 1e-8)")
    ir_lines.append("wd = group.get('wd', 0.0)")
    ir_lines.append("gamma = group.get('gamma', 0.01)")
    ir_lines.append("ns_steps = int(group.get('ns_steps', 5))")
    ir_lines.append("warmup = group.get('warmup', 0)")
    _std_hparams = {"lr", "beta1", "beta2", "eps", "wd", "gamma", "ns_steps", "warmup"}
    for hd in ir.hparams:
        if hd.name not in _std_hparams:
            ir_lines.append(f"{hd.name} = group.get({repr(hd.name)}, {repr(hd.default)})")
    ir_lines.append("p_rows  = float(p.shape[0])")
    ir_lines.append("p_cols  = float(p.shape[-1]) if p.ndim > 1 else 1.0")
    ir_lines.append("p_ndim  = float(p.ndim)")
    ir_lines.append("p_numel = float(p.numel())")
    ir_lines.append("state['step'] += 1")
    ir_lines.append("step_t = state['step']")
    ir_lines.append("step = float(step_t)")

    last_store_idx = -1
    for i, instr in enumerate(ir.instrs):
        if instr.op == "store_state":
            last_store_idx = i
    state_update_instrs = ir.instrs[:last_store_idx + 1]
    update_compute_instrs = ir.instrs[last_store_idx + 1:]

    for instr in state_update_instrs:
        ir_lines.append(op_to_code(instr))

    if enable_bias_correction and ema_states:
        ir_lines.append("# bias correction for EMA states")
        for s_name, beta_var in ema_states.items():
            ir_lines.append(f"{s_name}_bc = {s_name} / (1.0 - {beta_var} ** step_t)")
        for s_name in ema_states:
            ir_lines.append(f"{s_name} = {s_name}_bc")

    for instr in update_compute_instrs:
        ir_lines.append(op_to_code(instr))

    if enable_decoupled_wd:
        ir_lines.append("if wd != 0.0: param.mul_(1.0 - lr * wd)")
    ir_lines.append(f"update = {ir.update_var}")
    if enable_sanitize_update:
        ir_lines.append("update = update.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)")
    if enable_clip_update_rms:
        ir_lines.append("_rms = update.pow(2).mean().sqrt()")
        ir_lines.append(f"if _rms > {max_update_rms!r}: update = update / (_rms + 1e-6) * {max_update_rms!r}")
    ir_lines.append("if isinstance(update, torch.Tensor) and update.dtype != param.dtype: update = update.to(param.dtype)")
    ir_lines.append("param.add_(update, alpha=-lr)")

    init_lines_str = _indent("\n".join(init_lines), 16)
    bind_state_str = _indent("\n".join(bind_state + bind_global_state), 16)
    body_str = _indent("\n".join(ir_lines), 16)

    base_defaults: Dict[str, Any] = dict(
        lr=3e-4, beta1=0.9, beta2=0.999, eps=1e-8, wd=0.0,
        gamma=0.01, ns_steps=5,
    )
    base_defaults.update(defaults)
    hparam_overrides: Dict[str, float] = {}
    for hd in ir.hparams:
        hparam_overrides[hd.name] = hd.default
    base_defaults.update(hparam_overrides)
    init_sig = ", ".join(f"{k}={repr(v)}" for k, v in base_defaults.items())
    defaults_kv = init_sig

    if ir.hparams:
        hparam_doclines = "\n".join(
            f"      {hd.name}={repr(hd.default)}"
            + (f"  (range [{hd.low}, {hd.high}])" if hd.low is not None else "")
            + "  ← DSL hparam"
            for hd in ir.hparams
        )
    else:
        hparam_doclines = "      (none — using compiler defaults)"

    code = f"""
import math
import torch

class {class_name}(torch.optim.Optimizer):
    '''
    Auto-generated optimizer from DSL.
    NOTE: This is an eager backend (no foreach/fused).
    Supports: Adam/Lion/Muon/Shampoo/Sophia families.
    Hyperparameter defaults declared in DSL (agent-specified):
{hparam_doclines}
    '''

    def __init__(self, params, {init_sig}):
        defaults = dict({defaults_kv})
        super().__init__(params, defaults)
        self._global_state = {{}}
        self._mask_seed = {mask_seed}
        self._block_mask_granularity = {block_mask_granularity!r}

    @staticmethod
    def _coerce_like(ref, x, dtype=None):
        if isinstance(x, torch.Tensor):
            return x.to(device=ref.device, dtype=(dtype or x.dtype))
        return torch.as_tensor(x, device=ref.device, dtype=(dtype or ref.dtype))

    @staticmethod
    def _logical_not(x):
        if isinstance(x, torch.Tensor):
            return torch.logical_not(x.bool())
        return not bool(x)

    @staticmethod
    def _logical_and(a, b):
        if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
            ref = a if isinstance(a, torch.Tensor) else b
            a_t = a.bool() if isinstance(a, torch.Tensor) else torch.full_like(ref, bool(a), dtype=torch.bool)
            b_t = b.bool() if isinstance(b, torch.Tensor) else torch.full_like(ref, bool(b), dtype=torch.bool)
            return torch.logical_and(a_t, b_t)
        return bool(a) and bool(b)

    @staticmethod
    def _logical_or(a, b):
        if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
            ref = a if isinstance(a, torch.Tensor) else b
            a_t = a.bool() if isinstance(a, torch.Tensor) else torch.full_like(ref, bool(a), dtype=torch.bool)
            b_t = b.bool() if isinstance(b, torch.Tensor) else torch.full_like(ref, bool(b), dtype=torch.bool)
            return torch.logical_or(a_t, b_t)
        return bool(a) or bool(b)

    @staticmethod
    def _floordiv(a, b):
        if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
            ref = a if isinstance(a, torch.Tensor) else b
            a_t = {class_name}._coerce_like(ref, a)
            b_t = {class_name}._coerce_like(ref, b)
            return torch.div(a_t, b_t, rounding_mode='floor')
        return a // b

    @staticmethod
    def _modulo(a, b):
        if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
            ref = a if isinstance(a, torch.Tensor) else b
            a_t = {class_name}._coerce_like(ref, a)
            b_t = {class_name}._coerce_like(ref, b)
            return torch.remainder(a_t, b_t)
        return a % b

    @staticmethod
    def _as_int(x, minimum=1):
        if isinstance(x, torch.Tensor):
            if x.numel() != 1:
                raise ValueError("Expected scalar tensor for integer-like DSL argument")
            x = x.item()
        return max(minimum, int(x))

    @staticmethod
    def _newton_schulz5(G, steps=5):
        '''Polar Express iteration that maps G → a high-quality orthogonal factor.'''
        assert G.ndim == 2, f"polar() requires 2-D tensor, got shape {{G.shape}}"
        coeffs = [
            (8.1566, -22.4833, 15.8788),
            (4.0429,  -2.8089,  0.5000),
            (3.8917,  -2.7725,  0.5061),
            (3.2858,  -2.3681,  0.4645),
            (2.3465,  -1.7098,  0.4232),
        ]
        X = G.to(torch.float32)
        nrm = X.norm()
        if nrm < 1e-7:
            return G
        X = X / nrm
        transposed = X.shape[0] > X.shape[1]
        if transposed:
            X = X.T
        for i in range(steps):
            a, b, c = coeffs[min(i, len(coeffs) - 1)]
            A = X @ X.T
            B = b * A + c * (A @ A)
            X = a * X + B @ X
        if transposed:
            X = X.T
        return X.to(G.dtype)

    @staticmethod
    def _sigmoid_like(x):
        if isinstance(x, torch.Tensor):
            return torch.sigmoid(x)
        x = float(x)
        if x >= 0.0:
            z = math.exp(-x)
            return 1.0 / (1.0 + z)
        z = math.exp(x)
        return z / (1.0 + z)

    @staticmethod
    def _cosine_similarity(a, b, eps=1e-8):
        if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
            a32 = a.to(torch.float32).reshape(-1)
            b32 = b.to(torch.float32).reshape(-1)
            return (a32 * b32).sum() / (a32.norm() * b32.norm() + eps)
        a_f = float(a.item()) if isinstance(a, torch.Tensor) else float(a)
        b_f = float(b.item()) if isinstance(b, torch.Tensor) else float(b)
        denom = abs(a_f) * abs(b_f) + eps
        return (a_f * b_f) / denom

    @staticmethod
    def _block_inv_sqrt(A, steps=8, eps=1e-6):
        '''
        Approximate A^{{-1/2}} via coupled Denman-Beavers iterations.
        A should be a symmetric positive (semi-)definite matrix.
        '''
        assert A.ndim == 2 and A.shape[0] == A.shape[1], \
            f"block_inv_sqrt requires square matrix, got {{A.shape}}"
        n = A.shape[0]
        dtype = A.dtype
        A = A.to(torch.float32)
        nrm = A.norm() + eps
        Y = A / nrm
        Z = torch.eye(n, device=A.device, dtype=torch.float32)
        eye = torch.eye(n, device=A.device, dtype=torch.float32)
        for _ in range(steps):
            T = 0.5 * (3.0 * eye - Z @ Y)
            Y = Y @ T
            Z = T @ Z
        return (Z / (nrm ** 0.5 + eps)).to(dtype)

    @staticmethod
    def _block_reduce_broadcast(X, block_rows, block_cols, mode="mean"):
        assert X.ndim == 2, f"block_* requires 2-D tensor, got {{X.shape}}"
        br = {class_name}._as_int(block_rows)
        bc = {class_name}._as_int(block_cols)
        rows, cols = X.shape
        pad_r = (br - rows % br) % br
        pad_c = (bc - cols % bc) % bc
        if pad_r or pad_c:
            Xp = torch.nn.functional.pad(X, (0, pad_c, 0, pad_r))
        else:
            Xp = X
        nr = Xp.shape[0] // br
        nc = Xp.shape[1] // bc
        blocks = Xp.reshape(nr, br, nc, bc)
        if mode == "mean":
            reduced = blocks.mean(dim=(1, 3), keepdim=True)
        elif mode == "rms":
            reduced = blocks.pow(2).mean(dim=(1, 3), keepdim=True).sqrt()
        elif mode == "max":
            reduced = blocks.amax(dim=(1, 3), keepdim=True)
        elif mode == "min":
            reduced = blocks.amin(dim=(1, 3), keepdim=True)
        else:
            raise ValueError(f"Unknown block reduction mode: {{mode}}")
        expanded = reduced.expand(nr, br, nc, bc).reshape(Xp.shape[0], Xp.shape[1])
        return expanded[:rows, :cols]

    @staticmethod
    def _block_state_shape(ref, block_rows, block_cols):
        br = {class_name}._as_int(block_rows)
        bc = {class_name}._as_int(block_cols)
        return ((ref.shape[0] + br - 1) // br, (ref.shape[1] + bc - 1) // bc)

    @staticmethod
    def _block_state_compress(X, target_shape, block_rows, block_cols):
        br = {class_name}._as_int(block_rows)
        bc = {class_name}._as_int(block_cols)
        nr, nc = int(target_shape[0]), int(target_shape[1])

        if not isinstance(X, torch.Tensor):
            return torch.full((nr, nc), float(X), device='cpu', dtype=torch.float32)

        if X.ndim == 0:
            return torch.full((nr, nc), float(X.item()), device=X.device, dtype=X.dtype)

        if X.ndim == 2 and X.shape == (nr, nc):
            return X

        assert X.ndim == 2, f"state_block compression requires 2-D tensor, got {{X.shape}}"
        rows, cols = X.shape
        pad_r = (br - rows % br) % br
        pad_c = (bc - cols % bc) % bc
        if pad_r or pad_c:
            Xp = torch.nn.functional.pad(X, (0, pad_c, 0, pad_r))
        else:
            Xp = X
        got_nr = Xp.shape[0] // br
        got_nc = Xp.shape[1] // bc
        assert (got_nr, got_nc) == (nr, nc), f"state_block target shape mismatch: expected {{(nr, nc)}}, got {{(got_nr, got_nc)}}"
        blocks = Xp.to(torch.float32).reshape(got_nr, br, got_nc, bc)
        return blocks.mean(dim=(1, 3)).to(X.dtype)

    @staticmethod
    def _block_state_expand(S, full_shape, block_rows, block_cols):
        br = {class_name}._as_int(block_rows)
        bc = {class_name}._as_int(block_cols)
        rows, cols = int(full_shape[0]), int(full_shape[1])
        assert S.ndim == 2, f"state_block storage must be 2-D, got {{S.shape}}"
        expanded = S.repeat_interleave(br, dim=0).repeat_interleave(bc, dim=1)
        return expanded[:rows, :cols]

    @staticmethod
    def _block_cossim_broadcast(X, Y, block_rows, block_cols, eps=1e-8):
        assert X.ndim == 2 and Y.ndim == 2, f"block_cossim requires 2-D tensors, got {{X.shape}} and {{Y.shape}}"
        assert X.shape == Y.shape, f"block_cossim requires matching shapes, got {{X.shape}} and {{Y.shape}}"
        br = {class_name}._as_int(block_rows)
        bc = {class_name}._as_int(block_cols)
        rows, cols = X.shape
        pad_r = (br - rows % br) % br
        pad_c = (bc - cols % bc) % bc
        if pad_r or pad_c:
            Xp = torch.nn.functional.pad(X, (0, pad_c, 0, pad_r))
            Yp = torch.nn.functional.pad(Y, (0, pad_c, 0, pad_r))
        else:
            Xp, Yp = X, Y
        nr = Xp.shape[0] // br
        nc = Xp.shape[1] // bc
        xb = Xp.to(torch.float32).reshape(nr, br, nc, bc)
        yb = Yp.to(torch.float32).reshape(nr, br, nc, bc)
        dot = (xb * yb).sum(dim=(1, 3), keepdim=True)
        xnorm = xb.pow(2).sum(dim=(1, 3), keepdim=True).sqrt()
        ynorm = yb.pow(2).sum(dim=(1, 3), keepdim=True).sqrt()
        cos = dot / (xnorm * ynorm + eps)
        expanded = cos.expand(nr, br, nc, bc).reshape(Xp.shape[0], Xp.shape[1])
        return expanded[:rows, :cols].to(X.dtype)

    def _block_mask_broadcast(self, ref, prob, block_rows, block_cols, state, param_index):
        assert ref.ndim == 2, f"block_mask requires 2-D tensor reference, got {{ref.shape}}"
        br = {class_name}._as_int(block_rows)
        bc = {class_name}._as_int(block_cols)
        rows, cols = ref.shape
        if self._block_mask_granularity == "module":
            br = max(rows, 1)
            bc = max(cols, 1)
        pad_r = (br - rows % br) % br
        pad_c = (bc - cols % bc) % bc
        nr = (rows + pad_r) // br
        nc = (cols + pad_c) // bc

        if isinstance(prob, torch.Tensor) and prob.numel() != 1:
            assert prob.ndim == 2, f"block_mask tensor probability must be 2-D, got {{prob.shape}}"
            if pad_r or pad_c:
                Pp = torch.nn.functional.pad(prob, (0, pad_c, 0, pad_r))
            else:
                Pp = prob
            probs = Pp.to(torch.float32).reshape(nr, br, nc, bc).mean(dim=(1, 3), keepdim=True)
        else:
            p = float(prob.item()) if isinstance(prob, torch.Tensor) else float(prob)
            probs = torch.full((nr, 1, nc, 1), p, device=ref.device, dtype=torch.float32)

        probs = probs.clamp(0.0, 1.0)
        gen_key = "__block_mask_generator"
        device_key = "__block_mask_generator_device"
        if state.get(device_key) != str(ref.device):
            gen = torch.Generator(device=ref.device)
            gen.manual_seed(int(self._mask_seed + 1000003 * int(param_index)))
            state[gen_key] = gen
            state[device_key] = str(ref.device)
        mask = torch.bernoulli(probs, generator=state[gen_key])
        expanded = mask.expand(nr, br, nc, bc).reshape(rows + pad_r, cols + pad_c)
        return expanded[:rows, :cols].to(ref.dtype)

    @staticmethod
    def _low_rank_approx(X, rank):
        assert X.ndim == 2, f"low_rank/project_rank requires 2-D tensor, got {{X.shape}}"
        k = min({class_name}._as_int(rank), min(X.shape))
        if k >= min(X.shape):
            return X
        X32 = X.to(torch.float32)
        U, S, Vh = torch.linalg.svd(X32, full_matrices=False)
        Y = (U[:, :k] * S[:k]) @ Vh[:k, :]
        return Y.to(X.dtype)

    @staticmethod
    def _sketch_approx(X, rank):
        assert X.ndim == 2, f"sketch requires 2-D tensor, got {{X.shape}}"
        k = min({class_name}._as_int(rank), min(X.shape))
        if k >= min(X.shape):
            return X
        X32 = X.to(torch.float32)
        omega = torch.randn(X32.shape[1], k, device=X32.device, dtype=X32.dtype)
        Q, _ = torch.linalg.qr(X32 @ omega, mode='reduced')
        B = Q.transpose(-2, -1) @ X32
        Y = Q @ B
        return Y.to(X.dtype)

    @staticmethod
    def _project_fro(X, max_norm):
        limit = float(max_norm.item()) if isinstance(max_norm, torch.Tensor) else float(max_norm)
        nrm = X.norm()
        if nrm <= limit:
            return X
        return X * (limit / (nrm + 1e-8))

    @staticmethod
    def _project_psd(X):
        assert X.ndim == 2 and X.shape[0] == X.shape[1], \
            f"project_psd requires square matrix, got {{X.shape}}"
        X32 = X.to(torch.float32)
        S = 0.5 * (X32 + X32.T)
        evals, evecs = torch.linalg.eigh(S)
        evals = evals.clamp(min=0)
        Y = (evecs * evals.unsqueeze(0)) @ evecs.T
        return Y.to(X.dtype)

    @staticmethod
    def _where(cond, a, b):
        if not isinstance(cond, torch.Tensor):
            return a if cond else b
        cond_bool = cond.bool()
        if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
            return torch.where(cond_bool, a, b)
        if isinstance(a, torch.Tensor):
            return torch.where(cond_bool, a, torch.full_like(a, b))
        if isinstance(b, torch.Tensor):
            return torch.where(cond_bool, torch.full_like(b, a), b)
        return a if cond_bool.all() else b

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        _gnorm_sq = sum(
            p.grad.float().pow(2).sum()
            for group in self.param_groups
            for p in group['params']
            if p.grad is not None
        )
        global_gnorm = float(_gnorm_sq.sqrt())
        global_state = self._global_state
        _global_param_index = 0

        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
{ndim_guard_str}
                state = self.state[p]
                if '__param_index' not in state:
                    state['__param_index'] = _global_param_index
                param_index = int(state['__param_index'])
                _global_param_index += 1

                # init states
{init_lines_str}

                # bind states
{bind_state_str}

                # execute IR
{body_str}

        return loss
"""
    return textwrap.dedent(code).strip() + "\n"


# =========================
# 7) Public API: compile DSL -> class code
# =========================

@dataclass
class CompileResult:
    ok: bool
    errors: List[str]
    ir: Optional[IRProgram] = None
    python_code: Optional[str] = None
    # agent-declared hyperparameters, extracted for use by training script
    hparams: Optional[Dict[str, float]] = None  # {name: default_value}

def compile_dsl_to_torch(
    dsl_text: str,
    class_name: str = "CompiledOptimizer",
    kind_hint: str = "Any",
    defaults: Optional[Dict[str, Any]] = None,
) -> CompileResult:
    errors: List[str] = []
    defaults = defaults or dict(
        lr=3e-4, beta1=0.9, beta2=0.999, eps=1e-8, wd=0.0,
        gamma=0.01, ns_steps=5,   # Sophia clip threshold; Muon Newton-Schulz steps
    )

    try:
        prog = parse_program(dsl_text)
    except Exception as e:
        return CompileResult(ok=False, errors=[f"ParseError: {e}"])

    # optional meta-based constraint
    meta_kind = prog.meta.get("kind")
    if meta_kind in {"Vec1D", "Mat2D", "Any"}:
        kind_hint = meta_kind

    try:
        typecheck_program(prog, kind_hint=kind_hint)
    except Exception as e:
        return CompileResult(ok=False, errors=[f"TypeError: {e}"])

    try:
        lowerer = Lowerer()
        ir = lowerer.lower_program(prog)
    except Exception as e:
        return CompileResult(ok=False, errors=[f"LoweringError: {e}"])

    try:
        py = generate_torch_optimizer_code(class_name, ir, defaults,
                                           program=prog, kind_hint=kind_hint)
    except Exception as e:
        return CompileResult(ok=False, errors=[f"CodegenError: {e}"], ir=ir)

    # 提取 hparam 默认值字典，供训练脚本使用
    hparam_dict = {hd.name: hd.default for hd in prog.hparams}

    return CompileResult(ok=True, errors=[], ir=ir, python_code=py,
                         hparams=hparam_dict if hparam_dict else None)


# =========================
# 8) Demo
# =========================

if __name__ == "__main__":
    # ═══════════════════════════════════════════════════════════════════════════
    # DSL EXAMPLES covering all five optimizer families
    # ═══════════════════════════════════════════════════════════════════════════

    examples = {

        # ── Adam family ────────────────────────────────────────────────────────
        "Adam": """
meta kind = Any
state m = beta1 * m + (1 - beta1) * grad
state v = beta2 * v + (1 - beta2) * square(grad)
update = m / (sqrt(v) + eps)
""",

        # ── Lion family ────────────────────────────────────────────────────────
        # sign-based momentum; update direction only, no adaptive scaling
        "Lion": """
meta kind = Any
state m = beta1 * m + (1 - beta1) * grad
update = sign(m)
""",

        # ── Lion × Adam hybrid (adaptive sign) ────────────────────────────────
        "AdaptiveSign": """
meta kind = Any
state m = beta1 * m + (1 - beta1) * grad
state v = beta2 * v + (1 - beta2) * square(grad)
update = sign(m) / (sqrt(v) + eps)
""",

        # ── Muon family ────────────────────────────────────────────────────────
        # pure Newton-Schulz orthogonalization of gradient (Mat2D only)
        "Muon": """
meta kind = Mat2D
update = polar(grad)
""",

        # Muon with momentum
        "MuonMomentum": """
meta kind = Mat2D
state M = beta1 * M + (1 - beta1) * grad
update = polar(nesterov(M, grad, beta1))
""",

        # Muon + adaptive scaling (Muon × RMSProp)
        "MuonAdaptive": """
meta kind = Mat2D
state M = beta1 * M + (1 - beta1) * grad
state v = beta2 * v + (1 - beta2) * square(grad)
update = polar(M) / (sqrt(v) + eps)
""",

        # ── Shampoo family ─────────────────────────────────────────────────────
        # Left/right Kronecker factors; state_mat → (out,out), state_rmat → (in,in)
        "Shampoo": """
meta kind = Mat2D
state_mat  L = beta2 * L + (1 - beta2) * (grad @ T(grad))
state_rmat R = beta2 * R + (1 - beta2) * (T(grad) @ grad)
update = block_inv_sqrt(L) @ grad @ block_inv_sqrt(R)
""",

        # Shampoo + momentum direction
        "ShampooMomentum": """
meta kind = Mat2D
state M = beta1 * M + (1 - beta1) * grad
state_mat  L = beta2 * L + (1 - beta2) * (grad @ T(grad))
state_rmat R = beta2 * R + (1 - beta2) * (T(grad) @ grad)
update = block_inv_sqrt(L) @ M @ block_inv_sqrt(R)
""",

        # ── Sophia family ──────────────────────────────────────────────────────
        # Diagonal curvature estimate via EMA of grad^2; clip prevents large steps
        "SophiaLike": """
meta kind = Any
state m = beta1 * m + (1 - beta1) * grad
state h = beta2 * h + (1 - beta2) * square(grad)
update = m / clip(h, gamma)
""",

        # Sophia + normalized direction (row_norm for stability on Mat2D)
        "SophiaRowNorm": """
meta kind = Mat2D
state m = beta1 * m + (1 - beta1) * grad
state h = beta2 * h + (1 - beta2) * square(grad)
update = row_norm(m) / clip(h, gamma)
""",

        # ── Reduced-dimension + staged scaling family ─────────────────────────
        "NorMuonStyle": """
meta kind = Mat2D
state m = beta1 * m + (1 - beta1) * grad
state_row s = beta2 * s + (1 - beta2) * row_mean(square(m))
lookahead = nesterov(m, grad, beta1)
U = polar(lookahead)
step_size = rsqrt(s)
scaled = U * step_size
correction = norm(U) / (norm(scaled) + eps)
update = scaled * correction
""",

        "BlockRMSPrecond": """
meta kind = Mat2D
hparam tile = 16
state m = beta1 * m + (1 - beta1) * grad
tile_stat = block_rms(m, tile, tile)
update = m / (tile_stat + eps)
""",

        "MagmaRMSProp": """
meta kind = Mat2D
hparam lr    = 1e-3
hparam beta1 = 0.9
hparam beta2 = 0.99
hparam tau   = 0.2
hparam tile  = 16
hparam p     = 0.5
state m = beta1 * m + (1 - beta1) * grad
state v = beta2 * v + (1 - beta2) * square(grad)
state_block s[tile, tile] = 0.9 * s + 0.1 * sigmoid(block_cossim(m, grad, tile, tile) / tau)
base = grad / (sqrt(v) + eps)
mask = block_mask(base, p, tile, tile)
update = s * mask * base
""",

        "SketchProjectedShampooLite": """
meta kind = Mat2D
hparam rank = 32
state_mat L = beta2 * L + (1 - beta2) * (grad @ T(grad))
P = project_psd(L)
P_lr = low_rank(P, rank)
update = block_inv_sqrt(P_lr) @ sketch(grad, rank)
""",
    }

    for name, dsl_text in examples.items():
        print(f"\n{'='*60}")
        print(f"  Compiling: {name}")
        print(f"{'='*60}")
        res = compile_dsl_to_torch(dsl_text.strip(), class_name=f"{name}Optimizer")
        if not res.ok:
            print(f"  ✗ FAILED: {res.errors}")
        else:
            print(f"  ✓ OK  ({len(res.python_code)} chars generated)")
            # Uncomment to print full generated code:
            # print(res.python_code)
