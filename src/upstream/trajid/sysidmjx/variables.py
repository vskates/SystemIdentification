"""Named trainable PD gains. Numeric literals are fixed controller settings."""
from dataclasses import dataclass
from math import isfinite
from numbers import Real


@dataclass(frozen=True, eq=False)
class Variable:
    name: str
    initial: float | tuple[float, float]

    def __post_init__(self):
        if not self.name or "/" in self.name:
            raise ValueError("A Variable needs a nonempty name without '/'")
        values = self.initial if isinstance(self.initial, tuple) else (self.initial,)
        if isinstance(self.initial, tuple) and len(values) != 2:
            raise ValueError("A gain pair needs two initial values (kp, kd)")
        if not all(isinstance(v, Real) and isfinite(v) for v in values):
            raise ValueError("Variable initial values must be finite numbers")


class GainBindings:
    """Resolve joint gain declarations once, before tracing the controller."""

    def __init__(self, gains):
        self.joints = {}
        self.initial = {}
        self.roles = {}
        self.users = {}
        names = {}
        for joint, pair in gains.items():
            items = pair.initial if isinstance(pair, Variable) else pair
            if not isinstance(items, (tuple, list)) or len(items) != 2:
                raise ValueError(f"{joint} needs a (kp, kd) pair")
            bindings = []
            for role, item in zip(("kp", "kd"), items):
                variable = pair if isinstance(pair, Variable) else item
                if isinstance(variable, Variable):
                    if names.setdefault(variable.name, variable) is not variable:
                        raise ValueError(f"Different variables share the name {variable.name!r}")
                    paired = isinstance(pair, Variable)
                    value = item if paired else variable.initial
                    if not isinstance(value, Real):
                        raise ValueError(f"{joint}/{role} needs a scalar variable")
                    if value <= 0:
                        raise ValueError(f"{joint}/{role} needs a positive initial value for log-space CMA-ES")
                    key = f"{variable.name}/{role}" if paired else variable.name
                    if self.roles.setdefault(key, role) != role:
                        raise ValueError(f"{key} cannot share kp and kd bounds")
                    self.initial[key] = float(value)
                    self.users.setdefault(key, []).append(joint)
                    bindings.append(key)
                else:
                    if not isinstance(item, Real) or not isfinite(item):
                        raise ValueError(f"{joint}/{role} needs a finite number or Variable")
                    bindings.append(float(item))
            self.joints[joint] = tuple(bindings)

    def resolve(self, joint, values):
        return tuple(values[b] if isinstance(b, str) else b for b in self.joints[joint])
