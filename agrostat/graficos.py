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


# ----------------------------------------------------------------------------- v1.1: diagnóstico gráfico e estimação

def grafico_diagnostico(diag, arquivo: Optional[str] = None):
    """QQ-plot dos resíduos padronizados com envelope simulado de 95% + resíduos vs. ajustados."""
    estilo()
    e = diag.envelope
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.0, 3.5))
    a1.fill_between(e.teoricos, e.li, e.ls, color=PALETA[0], alpha=0.15, lw=0, label="Envelope 95%")
    a1.plot(e.teoricos, e.mediana, color=PALETA[0], lw=0.8, ls="--")
    fora = (e.observados < e.li - 1e-12) | (e.observados > e.ls + 1e-12)
    a1.scatter(e.teoricos[~fora], e.observados[~fora], s=14, color="#333333", zorder=3)
    a1.scatter(e.teoricos[fora], e.observados[fora], s=22, color=PALETA[3], zorder=4, label="Fora do envelope")
    a1.set_xlabel("Quantis teóricos (normal)")
    a1.set_ylabel("Resíduos padronizados")
    a1.set_title(f"QQ com envelope ({e.fora} de {e.n} fora; acaso ≤ {e.limite_acaso})", fontsize=10)
    a1.legend(fontsize=7.5, loc="upper left")
    rp = diag.residuos_padronizados
    a2.scatter(diag.ajustados, rp, s=14, color="#333333")
    a2.axhline(0, color=CINZA, lw=1)
    for v in (-3, 3):
        a2.axhline(v, color=PALETA[3], lw=0.8, ls=":")
    a2.set_xlabel("Valores ajustados")
    a2.set_ylabel("Resíduos padronizados")
    a2.set_title("Resíduos vs. ajustados", fontsize=10)
    for ax in (a1, a2):
        _virgula(ax)
        _virgula(ax, "x")
    fig.tight_layout()
    return fig if arquivo is None else _salvar(fig, arquivo)


def grafico_lineup(diag, arquivo: Optional[str] = None):
    """Protocolo lineup: 20 gráficos de resíduos vs. ajustados; um é o real (posição em diag.lineup)."""
    estilo()
    lp = diag.lineup
    n = len(lp.paineis)
    ncol = 5
    nlin = int(np.ceil(n / ncol))
    fig, axs = plt.subplots(nlin, ncol, figsize=(9, 1.9 * nlin), sharey=True)
    lim = max(np.max(np.abs(r)) for _, r in lp.paineis) * 1.05
    for k, ax in enumerate(np.ravel(axs)):
        if k >= n:
            ax.axis("off")
            continue
        f, r = lp.paineis[k]
        ax.scatter(f, r, s=6, color="#333333")
        ax.axhline(0, color=CINZA, lw=0.6)
        ax.set_ylim(-lim, lim)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        ax.set_title(str(k + 1), fontsize=9)
    fig.suptitle("Qual destes gráficos de resíduos é o real? (os outros vêm de um modelo correto)", fontsize=10)
    fig.tight_layout()
    return fig if arquivo is None else _salvar(fig, arquivo)


def grafico_meio_normal(env: dict, arquivo: Optional[str] = None, titulo: str = "Half-normal com envelope"):
    """Half-normal dos resíduos deviance de um GLM com envelope simulado (estilo pacote hnp)."""
    estilo()
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    t = env["teoricos"]
    ax.fill_between(t, env["li"], env["ls"], color=PALETA[0], alpha=0.15, lw=0, label="Envelope 95%")
    ax.plot(t, env["mediana"], color=PALETA[0], lw=0.8, ls="--")
    obs = env["observados"]
    fora = (obs < env["li"] - 1e-12) | (obs > env["ls"] + 1e-12)
    ax.scatter(t[~fora], obs[~fora], s=14, color="#333333", zorder=3)
    ax.scatter(t[fora], obs[fora], s=22, color=PALETA[3], zorder=4, label="Fora do envelope")
    ax.set_xlabel("Quantis teóricos (meio-normal)")
    ax.set_ylabel("|Resíduo deviance|")
    ax.set_title(f"{titulo} ({env['fora']} de {env['n']} fora)", fontsize=10)
    ax.legend(fontsize=7.5, loc="upper left")
    _virgula(ax)
    _virgula(ax, "x")
    return fig if arquivo is None else _salvar(fig, arquivo)


def grafico_estimacao(dados, fator: str, resposta: str, niveis: list, medias, referencia: str, pares: list,
                      gl: float, rotulo_y: str = "", unidade: str = "", limiar: Optional[float] = None,
                      arquivo: Optional[str] = None, alfa: float = 0.05):
    """Gráfico de estimação (Ho et al., 2019): em cima, os dados de cada tratamento; embaixo, a diferença
    de cada tratamento para a referência com IC e a curva de compatibilidade (distribuição t do efeito).

    pares: objetos com .a (tratamento), .diferenca, .li, .ls (IC ajustado do método de comparação).
    """
    estilo()
    medias = np.asarray(medias, float)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(max(4.2, 1.0 * len(niveis) + 1.6), 6.0),
                                 gridspec_kw={"height_ratios": [1.15, 1]}, sharex=True)
    rng = np.random.default_rng(3)
    for i, nv in enumerate(niveis):
        y = dados.loc[dados[fator].astype(str) == nv, resposta].to_numpy()
        cor = CINZA if nv == referencia else PALETA[0]
        a1.scatter(i + rng.uniform(-0.12, 0.12, len(y)), y, s=16, color=cor, alpha=0.7, linewidths=0, zorder=2)
        a1.hlines(medias[i], i - 0.22, i + 0.22, color="#222222", lw=2, zorder=3)
    a1.set_ylabel(rotulo_y or resposta)
    _virgula(a1)
    a2.axhline(0, color="#333333", lw=1)
    if limiar is not None:
        for v in (limiar, -limiar):
            a2.axhline(v, color=PALETA[1], ls="--", lw=1)
        a2.annotate("limiar de relevância", xy=(1.0, limiar), xycoords=("axes fraction", "data"),
                    xytext=(-2, 2), textcoords="offset points", ha="right", va="bottom", fontsize=7,
                    color=PALETA[1])
    tcrit = stats.t.ppf(1 - alfa / 2, gl)
    for p in pares:
        i = niveis.index(p.a)
        ep = (p.ls - p.li) / (2 * tcrit) if tcrit > 0 else 1.0
        grade = np.linspace(p.diferenca - 4 * ep, p.diferenca + 4 * ep, 200)
        dens = stats.t.pdf((grade - p.diferenca) / ep, gl)
        dens = 0.32 * dens / dens.max()
        sig = not (p.li <= 0 <= p.ls)
        cor = PALETA[0] if sig else CINZA
        a2.fill_betweenx(grade, i, i + dens, color=cor, alpha=0.25, lw=0)
        a2.vlines(i, p.li, p.ls, color=cor, lw=2)
        a2.scatter([i], [p.diferenca], s=36, color=cor, zorder=3)
    a2.set_ylabel(f"Diferença para {referencia}" + (f" ({unidade})" if unidade else ""))
    a2.set_xticks(range(len(niveis)), niveis)
    a2.set_xlim(-0.6, len(niveis) - 0.4)
    _virgula(a2)
    fig.tight_layout()
    return fig if arquivo is None else _salvar(fig, arquivo)


def grafico_medias_ajustadas(ma, dados, fator: str, resposta: str, rotulo_y: str = "", arquivo: Optional[str] = None,
                             alfa: float = 0.05):
    """Médias ajustadas pela covariável (± IC95%) com letras de Tukey-Kramer; pontos = dados brutos (não ajustados)."""
    estilo()
    fig, ax = plt.subplots(figsize=(max(4.0, 0.9 * len(ma.niveis) + 1.5), 3.8))
    rng = np.random.default_rng(1)
    t = stats.t.ppf(1 - alfa / 2, ma.gl)
    for i, nv in enumerate(ma.niveis):
        y = dados.loc[dados[fator].astype(str) == nv, resposta].to_numpy()
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(y)), y, s=14, color=CINZA, alpha=0.45, linewidths=0, zorder=2)
        ax.errorbar(i + 0.28, ma.medias[i], yerr=t * ma.ep[i], fmt="D", color=PALETA[0], ms=6, capsize=3, lw=1.4,
                    zorder=3)
        if ma.letras.get(nv):
            ax.annotate(ma.letras[nv], (i + 0.28, ma.medias[i] + t * ma.ep[i]), xytext=(0, 5),
                        textcoords="offset points", ha="center", fontsize=10, fontweight="bold", color=PALETA[0])
    ax.set_xticks(range(len(ma.niveis)), ma.niveis)
    ax.set_xlim(-0.5, len(ma.niveis) - 0.3)
    ax.set_ylabel(rotulo_y or resposta)
    ax.set_xlabel(fator + (f" ({ma.contexto})" if ma.contexto else ""))
    _virgula(ax)
    return fig if arquivo is None else _salvar(fig, arquivo)


def grafico_incremento(paineis: dict, controle: str, rotulo_y: str = "", arquivo: Optional[str] = None,
                       alfa: float = 0.05, nota: Optional[str] = None):
    """Incremento em relação ao controle (controle = 0%), um painel por contexto, com IC de Fieller.

    paineis: {título do painel: list[Incremento]}. Barras cheias = IC exclui 0% (difere do controle); barras claras
    = IC cruza 0% (não distinguível do controle). Rótulo com a variação; barras de erro com o IC simultâneo.
    """
    estilo()
    niveis = list(dict.fromkeys(x.nivel for lst in paineis.values() for x in lst))
    cor = {nv: PALETA[i % len(PALETA)] for i, nv in enumerate(niveis)}
    finitos = [v for lst in paineis.values() for x in lst for v in (x.li, x.ls, x.pct) if np.isfinite(v)]
    lo, hi = min(finitos + [0.0]), max(finitos + [0.0])
    margem = 0.12 * (hi - lo or 1)
    y0, y1 = lo - margem, hi + margem
    fig, eixos = plt.subplots(1, len(paineis), figsize=(max(4.2, 2.2 + 1.1 * len(niveis)) * len(paineis), 4.4),
                              sharey=True, squeeze=False)
    for ax, (titulo, lst) in zip(eixos[0], paineis.items()):
        xs = np.arange(len(lst))
        for x, inc in zip(xs, lst):
            cheio = inc.distinguivel
            ax.bar(x, inc.pct, 0.62, color=cor[inc.nivel], alpha=1.0 if cheio else 0.35,
                   edgecolor=cor[inc.nivel], linewidth=1.2, zorder=2)
            li = inc.li if np.isfinite(inc.li) else y0
            ls = inc.ls if np.isfinite(inc.ls) else y1
            ax.plot([x, x], [li, ls], color="black", lw=1.1, zorder=3)
            for lim, fin in ((li, np.isfinite(inc.li)), (ls, np.isfinite(inc.ls))):
                ax.plot([x - 0.09, x + 0.09], [lim, lim], color="black", lw=1.1, zorder=3) if fin else \
                    ax.annotate("", xy=(x, lim), xytext=(x, lim - np.sign(lim) * 0.06 * (y1 - y0)),
                                arrowprops=dict(arrowstyle="->", lw=1.1))
            txt = f"{inc.pct:+.0f}%".replace("+", "+").replace("-", "−")
            yt = inc.pct
            ax.annotate(txt, (x + 0.33, yt), ha="left", va="center", fontsize=8.5, fontweight="bold" if cheio else "normal",
                        color="black" if cheio else CINZA, zorder=4)
        ax.axhline(0, color="black", ls="--", lw=1)
        ax.set_xticks(xs, [i.nivel for i in lst])
        ax.set_title(titulo)
        ax.set_xlim(-0.6, len(lst) - 0.1)
        ax.set_ylim(y0, y1)
        ax.grid(axis="x", visible=False)
    eixos[0][0].set_ylabel(f"Variação em relação a {controle} (%)" + (f"\n{rotulo_y}" if rotulo_y else ""))
    eixos[0][0].annotate(f"{controle} = 0%", xy=(0, 0), xycoords=("axes fraction", "data"), xytext=(2, 3),
                         textcoords="offset points", fontsize=7.5, color=CINZA)
    nota = nota or (f"Barras: IC{int(100 * (1 - alfa))}% simultâneo (Fieller com crítico de Dunnett). "
                    "Barras claras: IC cruza 0%, não distinguível do controle.")
    fig.text(0.5, -0.02, nota, ha="center", fontsize=7.5, color=CINZA)
    fig.tight_layout()
    return _salvar(fig, arquivo)
