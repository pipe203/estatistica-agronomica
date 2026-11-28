"""Figuras no padrão de publicação: pontos individuais + média + IC95%, vírgula decimal, paleta acessível."""

from __future__ import annotations

from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import ticker  # noqa: E402
from scipy import stats  # noqa: E402

from .nucleo import fmt, ordem_niveis  # noqa: E402

# Okabe-Ito (seguro para daltônicos)
PALETA = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]
CINZA = "#6B6B6B"


def estilo() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#E6E6E6", "grid.linewidth": 0.6, "axes.axisbelow": True,
        "legend.frameon": False, "font.family": "DejaVu Sans",
    })


def _virgula(ax, eixo="y"):
    f = ticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
    (ax.yaxis if eixo == "y" else ax.xaxis).set_major_formatter(f)


def _salvar(fig, arquivo: Optional[str]):
    if arquivo:
        fig.savefig(arquivo)
        plt.close(fig)
    return arquivo


def grafico_medias(res, tm, comp=None, rotulo_y: str = "", rotulo_x: str = "", arquivo: Optional[str] = None,
                   fator: Optional[str] = None, alfa: float = 0.05):
    """Pontos individuais (unidades experimentais), média e IC95% do modelo, letras da comparação."""
    estilo()
    fator = fator or res.fatores_trat[0]
    d = res.dados
    fig, ax = plt.subplots(figsize=(max(4.0, 0.9 * len(tm.niveis) + 1.5), 3.8))
    rng = np.random.default_rng(1)
    ic = tm.ic(alfa)
    for i, nv in enumerate(tm.niveis):
        y = d.loc[d[fator] == nv, res.resposta].to_numpy()
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(y)), y, s=16, color=CINZA, alpha=0.55, linewidths=0, zorder=2)
        ax.errorbar(i + 0.28, tm.medias[i], yerr=[[tm.medias[i] - ic[i, 0]], [ic[i, 1] - tm.medias[i]]],
                    fmt="o", color=PALETA[0], ms=6, capsize=3, lw=1.4, zorder=3)
        if comp is not None and comp.letras.get(nv):
            ax.annotate(comp.letras[nv], (i + 0.28, ic[i, 1]), xytext=(0, 5), textcoords="offset points",
                        ha="center", va="bottom", fontsize=10, fontweight="bold", color=PALETA[0])
    ax.set_xticks(range(len(tm.niveis)), tm.niveis)
    ax.set_xlim(-0.5, len(tm.niveis) - 0.3)
    ax.set_ylabel(rotulo_y or res.resposta)
    ax.set_xlabel(rotulo_x or fator)
    _virgula(ax)
    return fig if arquivo is None else _salvar(fig, arquivo)


def grafico_regressao(res, reg, grau: Optional[int] = None, rotulo_x: str = "", rotulo_y: str = "",
                      arquivo: Optional[str] = None, ponto=None, alfa: float = 0.05):
    """Pontos individuais, médias ± IC95% e curva ajustada com equação, R² e ponto ótimo (se houver)."""
    estilo()
    grau = grau or reg.grau_recomendado
    d = res.dados
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    x_obs = d[reg.fator].astype(str).str.replace(",", ".").astype(float).to_numpy()
    ax.scatter(x_obs, d[res.resposta], s=14, color=CINZA, alpha=0.45, linewidths=0, zorder=2, label="Unidades")
    t = stats.t.ppf(1 - alfa / 2, reg.tabela_medias.gl)
    ax.errorbar(reg.niveis_x, reg.medias, yerr=t * reg.tabela_medias.ep, fmt="o", color=PALETA[0], capsize=3,
                ms=5, lw=1.2, zorder=3, label="Média ± IC95%")
    if grau:
        mdl = reg.modelos[grau]
        xs = np.linspace(reg.niveis_x.min(), reg.niveis_x.max(), 200)
        ax.plot(xs, mdl.prever(xs), color=PALETA[3], lw=1.8, zorder=4)
        txt = f"{mdl.equacao(casas=4 if abs(mdl.coef[-1]) < 0.01 else 3)}\nR² = {fmt(mdl.r2, 2)}"
        ax.text(0.02, 0.98, txt, transform=ax.transAxes, va="top", ha="left", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#DDDDDD"))
        if ponto is not None and ponto.dentro_da_faixa:
            ax.axvline(ponto.x, color=PALETA[2], ls="--", lw=1)
            ax.annotate(f"x = {fmt(ponto.x, 2)}", (ponto.x, ax.get_ylim()[1]), xytext=(4, -14),
                        textcoords="offset points", fontsize=8.5, color=PALETA[2])
    ax.set_xlabel(rotulo_x or reg.fator)
    ax.set_ylabel(rotulo_y or res.resposta)
    _virgula(ax)
    _virgula(ax, "x")
    ax.legend(loc="best", fontsize=8)
    return fig if arquivo is None else _salvar(fig, arquivo)


def grafico_interacao(res, a: str, b: str, rotulo_y: str = "", arquivo: Optional[str] = None, alfa: float = 0.05,
                      qm: Optional[float] = None, gl: Optional[float] = None):
    """Médias de A em cada nível de B (linhas). IC com o erro informado (padrão: o último estrato)."""
    estilo()
    d = res.dados
    if qm is None:
        qm, gl = list(res.erros.values())[-1]
    na = ordem_niveis(d[a])
    nb = ordem_niveis(d[b])
    n_cel = int(d.groupby([a, b]).size().iloc[0])
    ep = np.sqrt(qm / n_cel)
    t = stats.t.ppf(1 - alfa / 2, gl)
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    for k, nvb in enumerate(nb):
        m = [d[(d[a] == nva) & (d[b] == nvb)][res.resposta].mean() for nva in na]
        ax.errorbar(np.arange(len(na)) + (k - (len(nb) - 1) / 2) * 0.06, m, yerr=t * ep, marker="o", ms=5,
                    capsize=3, lw=1.5, color=PALETA[k % len(PALETA)], label=f"{b} = {nvb}")
    ax.set_xticks(range(len(na)), na)
    ax.set_xlabel(a)
    ax.set_ylabel(rotulo_y or res.resposta)
    ax.legend(fontsize=8)
    _virgula(ax)
    return fig if arquivo is None else _salvar(fig, arquivo)


def grafico_residuos(res, arquivo: Optional[str] = None):
    """Q-Q dos resíduos e resíduos vs. valores ajustados."""
    estilo()
    r = res.residuos
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.6, 3.3))
    (osm, osr), (sl, ic, _) = stats.probplot(r, dist="norm")
    a1.scatter(osm, osr, s=14, color=PALETA[0])
    a1.plot(osm, sl * np.asarray(osm) + ic, color=PALETA[3], lw=1)
    a1.set_xlabel("Quantis teóricos (normal)")
    a1.set_ylabel("Resíduos")
    a1.set_title("Q-Q dos resíduos")
    a2.scatter(res.ajustados, r, s=14, color=PALETA[0])
    a2.axhline(0, color=CINZA, lw=1)
    a2.set_xlabel("Valores ajustados")
    a2.set_ylabel("Resíduos")
    a2.set_title("Resíduos vs. ajustados")
    for ax in (a1, a2):
        _virgula(ax)
        _virgula(ax, "x")
    fig.tight_layout()
    return fig if arquivo is None else _salvar(fig, arquivo)


def grafico_diferencas(comp, unidade: str = "", limiar: Optional[float] = None, arquivo: Optional[str] = None):
    """Diferenças em relação à testemunha com IC (Dunnett), linha no zero e no limiar de relevância."""
    estilo()
    pares = comp.pares
    fig, ax = plt.subplots(figsize=(5.4, 0.55 * len(pares) + 1.4))
    for i, p in enumerate(pares):
        cor = PALETA[0] if p.p < comp.alfa else CINZA
        ax.errorbar(p.diferenca, i, xerr=[[p.diferenca - p.li], [p.ls - p.diferenca]], fmt="o", color=cor,
                    capsize=3, lw=1.4)
    ax.axvline(0, color="#333333", lw=1)
    if limiar is not None:
        for v in (limiar, -limiar):
            ax.axvline(v, color=PALETA[1], ls="--", lw=1)
    ax.set_yticks(range(len(pares)), [f"{p.a} − {p.b}" for p in pares])
    ax.set_xlabel(f"Diferença em relação à testemunha{(' (' + unidade + ')') if unidade else ''}")
    ax.grid(axis="y", visible=False)
    _virgula(ax, "x")
    return fig if arquivo is None else _salvar(fig, arquivo)


def grafico_curva(ajuste, x, y, rotulo_x: str = "", rotulo_y: str = "", arquivo: Optional[str] = None,
                  escala_log: bool = False):
    """Curva não linear (linear-platô, log-logística) sobre os pontos observados."""
    estilo()
    x, y = np.asarray(x, float), np.asarray(y, float)
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    lo = x[x > 0].min() / 2 if escala_log else x.min()
    x_plot = np.where(x > 0, x, lo) if escala_log else x   # dose zero desenhada na borda esquerda
    ax.scatter(x_plot, y, s=16, color=CINZA, alpha=0.6, linewidths=0)
    xs = np.geomspace(lo, x.max(), 300) if escala_log else np.linspace(lo, x.max(), 300)
    ax.plot(xs, ajuste.prever(xs), color=PALETA[3], lw=1.8)
    if escala_log:
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
        if np.any(x == 0):
            ax.annotate("0", (lo, 0), xycoords=("data", "axes fraction"), xytext=(0, -14),
                        textcoords="offset points", ha="center", fontsize=9)
    for nome, v in ajuste.derivados.items():
        if isinstance(v, dict) and "valor" in v:
            ax.axvline(v["valor"], color=PALETA[2], ls="--", lw=1)
            ax.annotate(f"{nome} = {fmt(v['valor'], 2)}", (v["valor"], ax.get_ylim()[1]), xytext=(4, -12),
                        textcoords="offset points", fontsize=8.5, color=PALETA[2])
    ax.set_xlabel(rotulo_x)
    ax.set_ylabel(rotulo_y)
    _virgula(ax)
    return fig if arquivo is None else _salvar(fig, arquivo)
