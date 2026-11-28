"""A safe calculator and unit converter (no eval).

`evaluate("15% of 240")`, `evaluate("square root of 144 plus 3")`, `convert(5, "miles", "km")`.
Spoken maths from speech recognition is normalised first ("times", "divided by", "squared"...).
Only numbers, + - * / ** %, parentheses and a few named functions are accepted, evaluated on the AST.
"""

from __future__ import annotations

import ast
import math
import operator
import re

MAX_LEN = 200
MAX_POWER = 1000
MAX_POWER_BITS = 100_000    # base bits x exponent: nested powers like ((9**999)**50)**50 grow without bound
MAX_RESULT_BITS = 400_000
_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
           ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}
_FUNCTIONS = {"sqrt": math.sqrt, "sin": lambda x: math.sin(math.radians(x)), "cos": lambda x: math.cos(math.radians(x)),
              "tan": lambda x: math.tan(math.radians(x)), "log": math.log10, "ln": math.log, "abs": abs,
              "round": round, "floor": math.floor, "ceil": math.ceil, "factorial": math.factorial,
              "exp": math.exp}
_CONSTANTS = {"pi": math.pi, "e": math.e}


class CalcError(ValueError):
    """The message is short and safe to say aloud."""


_WORD_NUMBERS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
                 "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
                 "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30,
                 "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_SCALE = {"hundred": 100, "thousand": 1000, "million": 1_000_000, "billion": 1_000_000_000, "lakh": 100_000,
          "lakhs": 100_000, "crore": 10_000_000, "crores": 10_000_000}
_PHRASES = [
    (r"\bto the power (?:of )?", " ** "), (r"\braised to (?:the power (?:of )?)?", " ** "),
    (r"\bsquared\b", " ** 2 "), (r"\bcubed\b", " ** 3 "),
    (r"\bsquare root (?:of )?", " sqrt "), (r"\bcube root (?:of )?", " cbrt "),
    (r"\b(?:multiplied by|times|into|x)\b", " * "), (r"[×x](?=\s*\d)", " * "), (r"÷", " / "),
    (r"\b(?:divided by|over)\b", " / "), (r"\bplus\b", " + "), (r"\b(?:minus|less)\b", " - "),
    (r"\bmod(?:ulo)?\b", " % "), (r"\bpoint\b", "."), (r"\bnatural log(?:arithm)?(?: of)?\b", " ln "),
    (r"\blog(?:arithm)?(?: base 10)?(?: of)?\b", " log "),
]


def _words_to_digits(text: str) -> str:
    """'twenty five' -> '25', 'two hundred' -> '200', 'three lakh' -> '300000'."""
    tokens = text.split()
    out: list[str] = []
    total: int | None = None
    current = 0
    for index, token in enumerate(tokens + [""]):
        following = tokens[index + 1] if index + 1 < len(tokens) else ""
        if re.fullmatch(r"\d+(?:\.\d+)?", token) and following in _SCALE:
            current += float(token)
            total = total or 0
        elif token in _WORD_NUMBERS:
            current += _WORD_NUMBERS[token]
            total = total or 0
        elif token in _SCALE:
            current = (current or 1) * _SCALE[token]
            if token not in ("hundred",):
                total = (total or 0) + current
                current = 0
            total = total if total is not None else 0
        else:
            if total is not None:
                out.append(str(total + current))
                total, current = None, 0
            if token:
                out.append(token)
    return " ".join(out)


def normalize(text: str) -> str:
    s = " " + text.lower().replace(",", "").replace("?", " ").replace("’", "'") + " "
    s = re.sub(r"\b(?:what's|what is|calculate|compute|how much is|equals?|please|jarvis)\b", " ", s)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*(?:%|percent)\s*of\s*", r"(\1/100)*", s)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*(?:%|percent)(?!\s*\w)", r"(\1/100)", s)
    s = _words_to_digits(s)
    for pattern, repl in _PHRASES:
        s = re.sub(pattern, repl, s)
    s = s.replace("^", "**").replace("^", "**")
    s = re.sub(r"(\d)\s*(?=[a-z(])", r"\1 ", s)
    s = re.sub(r"\b(sqrt|cbrt|sin|cos|tan|log|ln)\s+(\d+(?:\.\d+)?|pi|e)\b", r"\1(\2)", s)
    s = re.sub(r"\bof\b", " ", s)
    return " ".join(s.split())


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.Name) and node.id in _CONSTANTS:
        return _CONSTANTS[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _eval(node.operand)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and (abs(right) > MAX_POWER or (abs(left) > 1e6 and right > 50)
                                             or (isinstance(left, int) and isinstance(right, int) and right > 0
                                                 and left.bit_length() * right > MAX_POWER_BITS)):
            raise CalcError("That number is too large.")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise CalcError("You can't divide by zero.")
        result = _BINARY[type(node.op)](left, right)
        if isinstance(result, int) and result.bit_length() > MAX_RESULT_BITS:
            raise CalcError("That number is too large.")
        return result
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and len(node.args) == 1 and not node.keywords:
        name = node.func.id
        arg = _eval(node.args[0])
        if name == "cbrt":
            return math.copysign(abs(arg) ** (1 / 3), arg)
        if name in _FUNCTIONS:
            try:
                if name == "factorial":
                    if arg != int(arg) or not 0 <= arg <= 170:
                        raise CalcError("I can only do factorials of whole numbers up to 170.")
                    return _FUNCTIONS[name](int(arg))
                return _FUNCTIONS[name](arg)
            except (ValueError, OverflowError):
                raise CalcError("That isn't defined.") from None
    raise CalcError("I couldn't work that out.")


def format_number(value: float) -> str:
    if isinstance(value, complex) or value != value or value in (math.inf, -math.inf):
        raise CalcError("That isn't a number.")
    if abs(value) >= 1e15:
        return f"{value:.4g}"
    if value == int(value):
        return f"{int(value):,}".replace(",", "")
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    return text if text not in ("-0", "") else "0"


def evaluate(expression: str) -> str:
    if len(expression) > MAX_LEN:
        raise CalcError("That's too long to work out.")
    text = normalize(expression)
    if not text or not re.search(r"\d|\bpi\b|\be\b", text):
        raise CalcError("I couldn't work that out.")
    try:
        tree = ast.parse(text, mode="eval")
    except (SyntaxError, ValueError, RecursionError):
        raise CalcError("I couldn't work that out.") from None
    try:
        return format_number(_eval(tree))
    except (OverflowError, ZeroDivisionError):
        raise CalcError("That number is too large.") from None
    except RecursionError:
        raise CalcError("That's too complicated.") from None


# ---------------------------------------------------------------------------
# Units
# ---------------------------------------------------------------------------

# name -> (dimension, factor to the dimension's base unit)
_UNITS: dict[str, tuple[str, float]] = {}


def _add(dimension: str, factor: float, *names: str) -> None:
    for name in names:
        _UNITS[name] = (dimension, factor)


_add("length", 1, "meter", "meters", "metre", "metres", "m")
_add("length", 1000, "kilometer", "kilometers", "kilometre", "kilometres", "km", "kms")
_add("length", 0.01, "centimeter", "centimeters", "centimetre", "centimetres", "cm")
_add("length", 0.001, "millimeter", "millimeters", "millimetre", "millimetres", "mm")
_add("length", 1609.344, "mile", "miles", "mi")
_add("length", 0.9144, "yard", "yards", "yd")
_add("length", 0.3048, "foot", "feet", "ft")
_add("length", 0.0254, "inch", "inches", "in")
_add("mass", 1, "kilogram", "kilograms", "kg", "kgs", "kilo", "kilos")
_add("mass", 0.001, "gram", "grams", "g")
_add("mass", 1e-6, "milligram", "milligrams", "mg")
_add("mass", 0.45359237, "pound", "pounds", "lb", "lbs")
_add("mass", 0.028349523125, "ounce", "ounces", "oz")
_add("mass", 1000, "tonne", "tonnes", "metric ton", "metric tons")
_add("volume", 1, "liter", "liters", "litre", "litres", "l")
_add("volume", 0.001, "milliliter", "milliliters", "millilitre", "millilitres", "ml")
_add("volume", 3.785411784, "gallon", "gallons", "gal")
_add("volume", 0.946352946, "quart", "quarts")
_add("volume", 0.473176473, "pint", "pints")
_add("volume", 0.2365882365, "cup", "cups")
_add("volume", 0.0147867648, "tablespoon", "tablespoons", "tbsp")
_add("volume", 0.00492892159, "teaspoon", "teaspoons", "tsp")
_add("time", 1, "second", "seconds", "sec", "secs")
_add("time", 60, "minute", "minutes", "min", "mins")
_add("time", 3600, "hour", "hours", "hr", "hrs")
_add("time", 86400, "day", "days")
_add("time", 604800, "week", "weeks")
_add("speed", 1, "meters per second", "m/s", "mps")
_add("speed", 1000 / 3600, "kilometers per hour", "km/h", "kph", "kmh", "kmph", "kilometres per hour")
_add("speed", 0.44704, "miles per hour", "mph")
_add("speed", 0.514444, "knot", "knots")
_add("data", 1, "byte", "bytes")
_add("data", 1024, "kilobyte", "kilobytes", "kb")
_add("data", 1024 ** 2, "megabyte", "megabytes", "mb")
_add("data", 1024 ** 3, "gigabyte", "gigabytes", "gb")
_add("data", 1024 ** 4, "terabyte", "terabytes", "tb")
_add("area", 1, "square meter", "square meters", "square metre", "sq m")
_add("area", 1e6, "square kilometer", "square kilometers", "sq km")
_add("area", 0.09290304, "square foot", "square feet", "sq ft")
_add("area", 4046.8564224, "acre", "acres")
_add("area", 10000, "hectare", "hectares")
_TEMPERATURE = {"celsius": "c", "centigrade": "c", "c": "c", "degrees celsius": "c", "fahrenheit": "f", "f": "f",
                "degrees fahrenheit": "f", "kelvin": "k", "k": "k"}


def _unit_key(name: str) -> str:
    return re.sub(r"^(?:square|sq\.?)\s+", lambda m: "square ", " ".join(name.lower().strip(" .").split()))


def convert(value: float, source: str, target: str) -> str:
    """'5 miles' to 'kilometers' -> '8.04672'. Raises CalcError for unknown or mismatched units."""
    a, b = _unit_key(source), _unit_key(target)
    if a in _TEMPERATURE and b in _TEMPERATURE:
        x, y = _TEMPERATURE[a], _TEMPERATURE[b]
        kelvin = {"c": value + 273.15, "f": (value - 32) * 5 / 9 + 273.15, "k": value}[x]
        if kelvin < 0:
            raise CalcError("That is below absolute zero.")
        return format_number({"c": kelvin - 273.15, "f": (kelvin - 273.15) * 9 / 5 + 32, "k": kelvin}[y])
    ua, ub = _UNITS.get(a), _UNITS.get(b)
    if ua is None or ub is None:
        raise CalcError(f"I don't know the unit {source if ua is None else target}.")
    if ua[0] != ub[0]:
        raise CalcError(f"I can't convert {ua[0]} to {ub[0]}.")
    return format_number(value * ua[1] / ub[1])


def known_unit(name: str) -> bool:
    key = _unit_key(name)
    return key in _UNITS or key in _TEMPERATURE
