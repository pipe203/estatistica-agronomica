"""Modelos lineares generalizados (efeitos fixos): binomial (germinação, mortalidade) e Poisson (contagens).

Ajuste por IRLS. Teste do tratamento por razão de verossimilhança; com superdispersão
(dispersão de Pearson > 1), usa F quasi-verossimilhança. Médias na escala da resposta
(probabilidade ou taxa) com IC calculado na escala da ligação, como emmeans.
Efeito aleatório (GLMM) não é ajustado aqui: use o script R (glmmTMB) quando houver.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from scipy import special, stats

from .comparacoes import letras_cld
from .nucleo import DadosInvalidos, checar_colunas, fmt, ordem_niveis


def _matriz(d: pd.DataFrame, fatores: Sequence[str]) -> tuple[np.ndarray, list[str]]:
    blocos = [np.ones((len(d), 1))]
    nomes = ["(Intercepto)"]
    for f in fatores:
        niveis = ordem_niveis(d[f])
        for nv in niveis[1:]:
            blocos.append((d[f].astype(str) == nv).to_numpy(float)[:, None])
            nomes.append(f"{f}={nv}")
    return np.hstack(blocos), nomes


def _irls(X, y, peso_n, familia, offset, max_iter=100, tol=1e-10):
    n = len(y)
    if familia == "binomial":
        mu = (y * peso_n + 0.5) / (peso_n + 1)
        eta = special.logit(mu)
    else:
        eta = np.log(y + 0.5)
    beta = np.zeros(X.shape[1])
    dev_ant = np.inf
    for _ in range(max_iter):
        if familia == "binomial":
            mu = special.expit(eta)
            dmu = mu * (1 - mu)
            var = mu * (1 - mu) / peso_n
            z = (eta) + (y - mu) / dmu
            w = dmu ** 2 / var
        else:
            mu = np.exp(eta)
            z = (eta - offset) + (y - mu) / mu
            w = mu
        WX = X * w[:, None]
        beta = np.linalg.solve(X.T @ WX, WX.T @ z)
        eta = X @ beta + (offset if familia != "binomial" else 0)
        dev = _desvio(y, eta, peso_n, familia)
        if abs(dev - dev_ant) < tol * (abs(dev) + 1):
            break
        dev_ant = dev
    if familia == "binomial":
        mu = special.expit(eta)
        w = peso_n * mu * (1 - mu)
    else:
        mu = np.exp(eta)
        w = mu
    cov = np.linalg.inv(X.T @ (X * w[:, None]))
    return beta, cov, mu, dev


def _desvio(y, eta, peso_n, familia):
    if familia == "binomial":
        mu = special.expit(eta)
        k = y * peso_n
        return float(2 * np.sum(special.xlogy(k, k / (peso_n * mu)) +
                                special.xlogy(peso_n - k, (peso_n - k) / (peso_n * (1 - mu)))))
    mu = np.exp(eta)
    return float(2 * np.sum(special.xlogy(y, y / mu) - (y - mu)))


def residuos_deviance(y, mu, peso_n, familia):
    if familia == "binomial":
        k = y * peso_n
        d = 2 * (special.xlogy(k, k / (peso_n * mu)) + special.xlogy(peso_n - k, (peso_n - k) / (peso_n * (1 - mu))))
    else:
        d = 2 * (special.xlogy(y, y / mu) - (y - mu))
    return np.sign(y - mu) * np.sqrt(np.maximum(d, 0))


def envelope_meio_normal(X, y, peso_n, familia, offset, mu, n_sim: int = 199, nivel: float = 0.95,
                         semente: int = 20171110) -> dict:
    """Half-normal plot dos resíduos deviance com envelope simulado (Atkinson, 1985; pacote hnp).
    Simula respostas do modelo ajustado, reajusta e guarda os quantis de |resíduo| ordenado."""
    n = len(y)
    rng = np.random.default_rng(semente)
    sims = []
    for _ in range(n_sim):
        if familia == "binomial":
            ys = rng.binomial(peso_n.astype(int), mu) / peso_n
        else:
            ys = rng.poisson(mu).astype(float)
        try:
            _, _, mus, _ = _irls(X, ys, peso_n, familia, offset)
            sims.append(np.sort(np.abs(residuos_deviance(ys, np.clip(mus, 1e-12, 1 - 1e-12) if familia == "binomial"
                                                         else mus, peso_n, familia))))
        except np.linalg.LinAlgError:
            continue
    R = np.array(sims).T
    a = (1 - nivel) / 2
    li, med, ls = (np.quantile(R, q, axis=1) for q in (a, 0.5, 1 - a))
    obs = np.sort(np.abs(residuos_deviance(y, mu, peso_n, familia)))
    teo = stats.norm.ppf((np.arange(1, n + 1) + n - 0.125) / (2 * n + 0.5))
    abaixo = int(np.sum(obs < li - 1e-12))
    acima = int(np.sum(obs > ls + 1e-12))
    fora = abaixo + acima
    return {"teoricos": teo, "observados": obs, "li": li, "mediana": med, "ls": ls, "fora": fora, "n": n,
            "abaixo": abaixo, "acima": acima,
            "n_sim": R.shape[1], "limite_acaso": int(np.ceil(0.05 * n + 2 * np.sqrt(n * 0.05 * 0.95)))}


@dataclass
class ResultadoGLM:
    familia: str
    tratamento: str
    niveis: list[str]
    estimativas: np.ndarray     # escala da resposta (probabilidade ou taxa)
    li: np.ndarray
    ls: np.ndarray
    desvio: float
    gl_residuo: int
    dispersao: float
    teste: dict                 # estatística, gl, p, tipo
    pares: list[dict]
    letras: dict[str, str]
    alertas: list[str]
    envelope: Optional[dict] = None   # half-normal com envelope simulado (Moral, Hinde & Demétrio, 2017)


def glm_tratamentos(df: pd.DataFrame, tratamento: str, familia: str, sucessos: Optional[str] = None,
                    total: Optional[str] = None, contagem: Optional[str] = None, exposicao: Optional[str] = None,
                    bloco: Optional[str] = None, alfa: float = 0.05) -> ResultadoGLM:
    """GLM com tratamento (+ bloco fixo). Binomial: informe `sucessos` e `total` por unidade experimental.
    Poisson: informe `contagem` e, se as áreas/tempos diferem, `exposicao` (vira offset log)."""
    familia = familia.lower()
    if familia not in ("binomial", "poisson"):
        raise DadosInvalidos("familia deve ser 'binomial' ou 'poisson'.")
    cols = [tratamento] + ([bloco] if bloco else [])
    if familia == "binomial":
        checar_colunas(df, cols + [sucessos, total])
        k = pd.to_numeric(df[sucessos]).to_numpy(float)
        nt = pd.to_numeric(df[total]).to_numpy(float)
        if np.any(k > nt) or np.any(nt <= 0):
            raise DadosInvalidos("Sucessos devem estar entre 0 e o total, e o total deve ser > 0.")
        y, peso_n, offset = k / nt, nt, np.zeros(len(df))
    else:
        checar_colunas(df, cols + [contagem] + ([exposicao] if exposicao else []))
        y = pd.to_numeric(df[contagem]).to_numpy(float)
        peso_n = np.ones(len(df))
        offset = np.log(pd.to_numeric(df[exposicao]).to_numpy(float)) if exposicao else np.zeros(len(df))
    d = df[cols].astype(str).reset_index(drop=True)
    fatores = ([bloco] if bloco else []) + [tratamento]
    X, nomes = _matriz(d, fatores)
    beta, cov, mu, dev = _irls(X, y, peso_n, familia, offset)
    gl_res = len(y) - np.linalg.matrix_rank(X)
    if familia == "binomial":
        pearson = float(np.sum(peso_n * (y - mu) ** 2 / (mu * (1 - mu))))
    else:
        pearson = float(np.sum((y - mu) ** 2 / mu))
    phi = pearson / gl_res if gl_res > 0 else np.nan
    quasi = gl_res > 0 and phi > 1.0
    X0, _ = _matriz(d, [bloco] if bloco else [])
    _, _, _, dev0 = _irls(X0, y, peso_n, familia, offset)
    gl_t = X.shape[1] - X0.shape[1]
    if quasi:
        f = ((dev0 - dev) / gl_t) / phi
        teste = {"tipo": "F (quasi)", "estatistica": f, "gl": (gl_t, gl_res), "p": float(stats.f.sf(f, gl_t, gl_res))}
        cov = cov * phi
    else:
        chi = dev0 - dev
        teste = {"tipo": "Razão de verossimilhança (χ²)", "estatistica": chi, "gl": gl_t,
                 "p": float(stats.chi2.sf(chi, gl_t))}
    # médias marginais: bloco na média da escala da ligação
    niveis = ordem_niveis(d[tratamento])
    L = []
    for nv in niveis:
        lin = np.zeros(X.shape[1])
        lin[0] = 1
        for j, nm in enumerate(nomes):
            if bloco and nm.startswith(f"{bloco}="):
                lin[j] = 1 / d[bloco].nunique()
            if nm == f"{tratamento}={nv}":
                lin[j] = 1
        L.append(lin)
    L = np.array(L)
    eta = L @ beta
    se = np.sqrt(np.einsum("ij,jk,ik->i", L, cov, L))
    z = stats.norm.ppf(1 - alfa / 2)
    inv = special.expit if familia == "binomial" else np.exp
    est, li, ls = inv(eta), inv(eta - z * se), inv(eta + z * se)
    # pares na escala da ligação, ajuste de Tukey assintótico (como emmeans)
    k = len(niveis)
    pares, dif = [], set()
    for i, j in combinations(range(k), 2):
        c = L[j] - L[i]
        dlt = float(c @ beta)
        sdl = float(np.sqrt(c @ cov @ c))
        p = float(stats.studentized_range.sf(abs(dlt) / sdl * np.sqrt(2), k, 1e6))
        razao = float(np.exp(dlt))
        pares.append({"a": niveis[j], "b": niveis[i],
                      "razao": razao, "medida": "razão de chances" if familia == "binomial" else "razão de taxas",
                      "p": p})
        if p < alfa:
            dif.add(frozenset((niveis[i], niveis[j])))
    letras = letras_cld(niveis, est, dif)
    alertas = []
    if quasi and phi > 1.5:
        alertas.append(f"Superdispersão (φ = {phi:.2f}): erros-padrão inflados por φ (quasi). "
                       "Com repetições como unidades, prefira GLMM com efeito aleatório da unidade (script R, glmmTMB).")
    if familia == "binomial":
        tr = d[tratamento].to_numpy()
        if any(np.all(y[tr == nv] == 0) or np.all(y[tr == nv] == 1) for nv in niveis):
            alertas.append("Algum tratamento tem 0% ou 100% em todas as repetições (separação): estimativas e IC "
                           "desse nível não são confiáveis; relate a proporção observada e use teste exato ou modelo penalizado.")
    mu_c = np.clip(mu, 1e-12, 1 - 1e-12) if familia == "binomial" else mu
    env = envelope_meio_normal(X, y, peso_n, familia, offset, mu_c)
    if env["fora"] > env["limite_acaso"]:
        if env["acima"] >= env["abaixo"]:
            alertas.append(f"{env['acima']} resíduos acima do envelope do half-normal (o acaso explica até "
                           f"{env['limite_acaso']} fora): há mais variação que o modelo {familia} prevê (superdispersão) "
                           "ou valores atípicos. Prefira GLMM com efeito da unidade ou binomial negativa (script R).")
        else:
            alertas.append(f"{env['abaixo']} resíduos abaixo do envelope do half-normal: as repetições variam menos que o "
                           f"modelo {familia} prevê (subdispersão, φ = {fmt(phi, 2)}). Os erros-padrão ficam conservadores; "
                           "confira se as unidades experimentais são de fato independentes e se a contagem está correta.")
    return ResultadoGLM(familia, tratamento, niveis, est, li, ls, dev, int(gl_res), float(phi), teste, pares,
                        letras, alertas, env)
