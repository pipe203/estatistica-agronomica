"""agrostat — análise de experimentos agronômicos com validação contra resultados publicados.

Depende só de numpy, scipy, pandas e matplotlib.
"""

__version__ = "1.1.1"

from . import ancova, anova, comparacoes, diagnostico, glm, graficos, poder, regressao, relatorio, script_r  # noqa: E402,F401
from .anova import (dbc, dic, dql, faixas, fatorial, fatorial_adicional, medias,  # noqa: E402,F401
                    parcela_subdividida)
from .comparacoes import contraste, dunnett, scott_knott, tukey  # noqa: E402,F401
