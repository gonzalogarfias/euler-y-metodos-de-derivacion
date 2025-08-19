from typing import Dict, Tuple, List
import re

PI = 3.1415926535897932384626433832795028841971
TWO_PI = 2.0 * PI
HALF_PI = PI / 2.0
E = 2.7182818284590452353602874713527

def _abs(x: float) -> float:
    return -x if x < 0 else x

def _pow(a: float, b: float) -> float:
    if isinstance(b, int):
        if b == 0: return 1.0
        neg = b < 0
        n = -b if neg else b
        res = 1.0
        base = a
        while n:
            if n & 1:
                res *= base
            base *= base
            n >>= 1
        return 1.0/res if neg else res
    if a <= 0:
        raise ValueError("pow base must be > 0 para exponente real")
    return exp(b * log(a))

def _wrap_two_pi(x: float) -> float:
    k = int(x / TWO_PI)
    x = x - k * TWO_PI
    if x > PI:
        x -= TWO_PI
    if x < -PI:
        x += TWO_PI
    return x

def exp(x: float) -> float:
    LN2 = 0.6931471805599453094
    n = int(x / LN2)
    r = x - n * LN2
    term = 1.0
    s = 1.0
    for k in range(1, 30):
        term *= r / k
        s += term
        if _abs(term) < 1e-15: break
    if n >= 0:
        return s * (1 << n)
    else:
        return s / float(1 << (-n))

def log(x: float) -> float:
    if x <= 0:
        raise ValueError("log domain error: x debe ser > 0")
    y = 0.0
    t = x; k = 0
    while t >= 2.0:
        t *= 0.5; k += 1
    while t < 1.0:
        t *= 2.0; k -= 1
    LN2 = 0.6931471805599453094
    y = k * LN2 + (t - 1.0)
    for _ in range(50):
        ey = exp(y)
        y -= (ey - x) / ey
        if _abs(ey - x) < 1e-12: break
    return y

def sqrt(x: float) -> float:
    if x < 0:
        raise ValueError("sqrt domain error: x debe ser >= 0")
    if x == 0: return 0.0
    y = x
    for _ in range(40):
        y_next = 0.5 * (y + x / y)
        if _abs(y_next - y) < 1e-15:
            return y_next
        y = y_next
    return y

def sin(x: float) -> float:
    x = _wrap_two_pi(x)
    s = x
    x2 = x * x
    sign = -1.0
    denom = 6.0
    power = x * x2
    for k in range(1, 15):
        s += sign * (power / denom)
        power *= x2
        a = 2*k + 1
        denom *= (a+1) * (a+2)
        sign = -sign
    return s

def cos(x: float) -> float:
    x = _wrap_two_pi(x)
    s = 1.0
    x2 = x * x
    sign = -1.0
    denom = 2.0
    power = x2
    for k in range(1, 15):
        s += sign * (power / denom)
        power *= x2
        a = 2*k
        denom *= (a+1) * (a+2)
        sign = -sign
    return s

def tan(x: float) -> float:
    c = cos(x)
    if _abs(c) < 1e-15:
        raise ValueError("tan indefinida (cos≈0)")
    return sin(x) / c

def sinh(x: float) -> float:
    ex = exp(x); enx = 1.0/ex
    return 0.5*(ex - enx)

def cosh(x: float) -> float:
    ex = exp(x); enx = 1.0/ex
    return 0.5*(ex + enx)

def tanh(x: float) -> float:
    ex = exp(x); enx = 1.0/ex
    return (ex - enx) / (ex + enx)

_ALLOWED = {
    "pi": PI, "e": E,
    "sin": sin, "cos": cos, "tan": tan,
    "sinh": sinh, "cosh": cosh, "tanh": tanh,
    "exp": exp, "log": log, "sqrt": sqrt,
    "abs": _abs, "pow": _pow, "min": min, "max": max
}

def safe_eval(expr: str, **vars):
    scope = {**_ALLOWED, **vars}
    return eval(expr, {"__builtins__": {}}, scope)

def euler_method(f_expr: str, x0: float, y0: float, xf: float=None, h: float=None, n_steps: int=None):
    if h is None and n_steps is None:
        raise ValueError("Debes proporcionar h o n_steps.")
    if xf is None and h is None:
        raise ValueError("Debes proporcionar xf si no das h.")
    if n_steps is None:
        if h == 0:
            raise ValueError("h no puede ser 0")
        total = (xf - x0) / h
        n_steps = int(total) if total == int(total) else int(total) + 1
        if n_steps < 1:
            n_steps = 1
    if h is None:
        h = (xf - x0) / n_steps
    if xf is None:
        xf = x0 + n_steps * h

    rows = []
    x, y = float(x0), float(y0)
    f_val = safe_eval(f_expr, x=x, y=y)
    rows.append((0, x, y, f_val))
    for i in range(1, n_steps+1):
        f_val = safe_eval(f_expr, x=x, y=y)
        y_next = y + h * f_val
        x_next = x + h
        rows.append((i, x_next, y_next, safe_eval(f_expr, x=x_next, y=y_next)))
        x, y = x_next, y_next

    return {"rows": rows, "meta": {"h": h, "n_steps": n_steps, "x0": x0, "y0": y0, "xf": xf}}

def derivative_forward(expr: str, x: float, h: float=1e-4):
    return (safe_eval(expr, x=x+h) - safe_eval(expr, x=x)) / h

def derivative_backward(expr: str, x: float, h: float=1e-4):
    return (safe_eval(expr, x=x) - safe_eval(expr, x=x-h)) / h

def derivative_central(expr: str, x: float, h: float=1e-4):
    return (safe_eval(expr, x=x+h) - safe_eval(expr, x=x-h)) / (2*h)

def derivative_richardson(expr: str, x: float, h: float=1e-2):
    D_h = derivative_central(expr, x, h)
    D_h2 = derivative_central(expr, x, h/2.0)
    return D_h2 + (D_h2 - D_h)/3.0
