"""Validação contra resultados publicados de livros-texto e cursos (saídas do R/SAS impressas).

Fontes:
  - DSFAIR (Paul Schmidt, https://schmidtpaul.github.io/dsfair_quarto): Mead (1993) DIC, Clewer &
    Scarisbrick (2001) DBC, Gomez & Gomez (1984) fatorial em DBC e parcela subdividida. Os dados não são
    redistribuídos (CC BY-NC); o teste busca o commit fixado ou pula sem rede.
  - agridat::bridges.cucumber (MIT), local Clemson: quadrado latino 4 × 4. Dados em validacao/dados/.

O que se compara: F, p, erro-padrão da média, GL do erro e a PARTIÇÃO das letras (quais pares compartilham
letra), que é o que importa; a escolha de quais letras usar varia entre pacotes.
"""

import os
import subprocess
import sys
from itertools import combinations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import agrostat as ag  # noqa: E402
from agrostat import comparacoes as cp  # noqa: E402
from agrostat.anova import RESIDUO, TabelaMedias, erro_combinado_subdividida  # noqa: E402
from agrostat.nucleo import ordem_niveis  # noqa: E402

DADOS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dados")
DSFAIR_URL = "https://github.com/SchmidtPaul/dsfair_quarto"
DSFAIR_SHA = "73ca31890967d26bf45a4d9f4bf70e4779f8d891"
DSFAIR_ARQS = ["Mead1993.csv", "riceRCBD.csv", "Gomez&Gomez1984.csv", "Clewer&Scarisbrick2001.csv"]


def _completa(pasta):
    return pasta and all(os.path.exists(os.path.join(pasta, a)) for a in DSFAIR_ARQS)


def _pasta_dsfair():
    env = os.environ.get("AGROSTAT_DSFAIR")
    if _completa(env):
        return env
    base = os.path.expanduser("~/.cache/agrostat/dsfair")
    data = os.path.join(base, "data")
    if _completa(data):
        return data
    try:
        os.makedirs(base, exist_ok=True)

        def git(*a):
            subprocess.run(["git", "-C", base, *a], check=True, capture_output=True, timeout=180)

        if not os.path.isdir(os.path.join(base, ".git")):
            git("init", "-q")
            git("remote", "add", "origin", DSFAIR_URL)
        git("config", "core.sparseCheckout", "true")
        with open(os.path.join(base, ".git", "info", "sparse-checkout"), "w") as fh:
            fh.write("".join(f"/data/{a}\n" for a in DSFAIR_ARQS))
        git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", DSFAIR_SHA)
        git("checkout", "-q", "FETCH_HEAD")
    except Exception:
        return None
    return data if _completa(data) else None


@pytest.fixture(scope="module")
def dsfair():
    pasta = _pasta_dsfair()
    if pasta is None:
        pytest.skip("dados do DSFAIR indisponíveis (sem rede e sem AGROSTAT_DSFAIR)")
    return lambda nome: pd.read_csv(os.path.join(pasta, nome))


def compartilham(letras: dict) -> set:
    """Pares de níveis que têm ao menos uma letra em comum."""
    return {frozenset((a, b)) for a, b in combinations(letras, 2) if set(letras[a]) & set(letras[b])}


def de_grupos(*grupos) -> set:
    """Pares que compartilham letra quando os grupos são disjuntos (ex.: {v1, v3}, {v4}, {v2})."""
    s = set()
    for g in grupos:
        s |= {frozenset(p) for p in combinations(sorted(g), 2)}
    return s


def lsd_letras(tm: TabelaMedias, alfa=0.05) -> dict:
    t = stats.t.ppf(1 - alfa / 2, tm.gl)
    dif = {frozenset((tm.niveis[i], tm.niveis[j])) for i, j in combinations(range(len(tm.niveis)), 2)
           if abs(tm.medias[i] - tm.medias[j]) > t * tm.epd}
    return cp.letras_cld(tm.niveis, tm.medias, dif)


# ----------------------------------------------------------------------------- DIC: Mead (1993)

def test_mead1993_dic(dsfair):
    r = ag.dic(dsfair("Mead1993.csv"), "yield", "variety")
    ln = r.linha("variety")
    assert ln.f == pytest.approx(23.418, abs=5e-4)
    assert ln.p == pytest.approx(9.439e-07, rel=1e-3)
    tm = ag.medias(r, "variety")
    assert tm.gl == 20 and tm.ep == pytest.approx(1.75, abs=5e-3)
    assert compartilham(cp.tukey(tm).letras) == de_grupos({"v1", "v3"}, {"v4"}, {"v2"})


# ----------------------------------------------------------------------------- DBC: Clewer & Scarisbrick (2001)

def test_clewer2001_dbc(dsfair):
    r = ag.dbc(dsfair("Clewer&Scarisbrick2001.csv"), "yield", "cultivar", "block")
    assert r.linha("cultivar").f == pytest.approx(5.525, abs=5e-4)
    assert r.linha("cultivar").p == pytest.approx(0.036730, abs=5e-6)
    assert r.linha("block").f == pytest.approx(12.225, abs=5e-4)
    tm = ag.medias(r, "cultivar")
    assert tm.ep == pytest.approx(0.365, abs=5e-4)
    publicado = {"C1": "a", "C3": "a", "C2": "ab", "C4": "b"}       # t (LSD) sem ajuste
    assert compartilham(lsd_letras(tm)) == compartilham(publicado)


# ----------------------------------------------------------------------------- DQL: Bridges (1989), agridat

def test_bridges1989_dql():
    d = pd.read_csv(os.path.join(DADOS, "bridges_cucumber_clemson.csv"))
    r = ag.dql(d, "yield", "gen", "row", "col")
    assert r.linha("gen").f == pytest.approx(9.3683, abs=5e-4)
    assert r.linha("gen").p == pytest.approx(0.01110, abs=5e-5)
    assert r.linha("row").f == pytest.approx(3.7589, abs=5e-4)
    assert r.linha("col").f == pytest.approx(2.9252, abs=5e-4)
    tm = ag.medias(r, "gen")
    assert tm.ep == pytest.approx(3.42, abs=5e-3)
    publicado = {"Poinsett": "a", "Sprint": "a", "Guardian": "ab", "Dasher": "b"}
    assert compartilham(cp.tukey(tm).letras) == compartilham(publicado)


# ----------------------------------------------------------------------------- fatorial em DBC: Gomez & Gomez

def test_gomez_fatorial_dbc(dsfair):
    r = ag.fatorial(dsfair("riceRCBD.csv"), "yield", ["N", "G"], bloco="rep")
    for fonte, sq in [("N", 30480453), ("G", 89885035), ("rep", 1084820), ("N:G", 69378044),
                      (RESIDUO, 18129432)]:
        assert r.linha(fonte).sq == pytest.approx(sq, abs=1)
    assert r.linha(RESIDUO).gl == 46
    assert r.linha("N:G").f == pytest.approx(11.7356, abs=5e-4)
    qm, _ = r.erros[RESIDUO]
    assert np.sqrt(qm / 3) == pytest.approx(362, abs=0.5)          # EP de N dentro de G


# ----------------------------------------------------------------------------- parcela subdividida: Gomez & Gomez

def _tukey_dentro(d, fator, dentro, nivel, qm, gl, n):
    sub = d[d[dentro] == nivel]
    niveis = ordem_niveis(sub[fator])
    m = np.array([sub.loc[sub[fator] == nv, "yield"].mean() for nv in niveis])
    return cp.tukey(TabelaMedias(niveis, m, n, qm, gl, "Erro combinado")).letras


def test_gomez_parcela_subdividida(dsfair):
    d = dsfair("Gomez&Gomez1984.csv")
    r = ag.parcela_subdividida(d, "yield", parcela="N", subparcela="G", bloco="rep")
    for fonte, f in [("N", 10.9849), ("G", 85.7416), ("N:G", 13.2360), ("rep", 0.9774)]:
        assert r.linha(fonte).f == pytest.approx(f, abs=5e-4), fonte
    qc, glc = erro_combinado_subdividida(r)
    assert glc == pytest.approx(41.9, abs=0.05)
    assert np.sqrt(qc / 3) == pytest.approx(366, abs=0.5)
    resto = {"Koopa", "Diddy", "Toad", "Yoshi", "Peach"}
    esperado = {
        "Nala": de_grupos({"Goomba"}, resto),
        "Pumba": de_grupos({"Peach", "Yoshi"}, {"Goomba", "Koopa", "Diddy", "Toad"}),
        "Simba": compartilham({"Goomba": "a", "Koopa": "ab", "Diddy": "bc", "Toad": "bc", "Yoshi": "cd",
                               "Peach": "d"}),
        "Timon": de_grupos({"Goomba"}, resto),
    }
    for g, pares in esperado.items():
        assert compartilham(_tukey_dentro(d, "N", "G", g, qc, glc, 3)) == pares, g
