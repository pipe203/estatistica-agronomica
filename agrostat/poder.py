"""Planejamento: repetições necessárias e diferença mínima detectável (t não central exato)."""

from __future__ import annotations

import math

import numpy as np
from scipy import stats


def poder_duas_medias(r: int, cv: float, delta: float, alfa: float = 0.05, gl_erro: float | None = None) -> float:
    """Poder para detectar diferença delta (% da média) entre dois tratamentos com r repetições cada.

    gl_erro: GL do resíduo do experimento planejado (padrão: 2r − 2, comparação isolada).
    """
    gl = gl_erro if gl_erro is not None else 2 * r - 2
    ncp = (delta / cv) / math.sqrt(2 / r)
    tc = stats.t.ppf(1 - alfa / 2, gl)
    return float(1 - stats.nct.cdf(tc, gl, ncp) + stats.nct.cdf(-tc, gl, ncp))


def repeticoes_necessarias(cv: float, delta: float, alfa: float = 0.05, poder: float = 0.80,
                           n_trat: int | None = None, blocos: bool = False, r_max: int = 1000) -> int:
    """Menor r com poder ≥ alvo. Com n_trat, usa os GL do resíduo do DIC/DBC planejado."""
    for r in range(2, r_max + 1):
        if n_trat:
            gl = (n_trat - 1) * (r - 1) if blocos else n_trat * (r - 1)
        else:
            gl = 2 * r - 2
        if gl > 0 and poder_duas_medias(r, cv, delta, alfa, gl) >= poder:
            return r
    return r_max


def diferenca_minima_detectavel(cv: float, r: int, gl_erro: float, alfa: float = 0.05, poder: float = 0.80) -> float:
    """Menor diferença (% da média) detectável com o poder pedido — use para relatar a sensibilidade do ensaio."""
    lo, hi = 0.01, 1000.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if poder_duas_medias(r, cv, mid, alfa, gl_erro) >= poder:
            hi = mid
        else:
            lo = mid
    return hi


def tabela_repeticoes(cvs=(5, 10, 15, 20, 25, 30), deltas=(10, 15, 20, 30), alfa=0.05, poder=0.80):
    return {cv: {d: repeticoes_necessarias(cv, d, alfa, poder) for d in deltas} for cv in cvs}
