# =============================================================================
# Gabarito do agrostat no R
# -----------------------------------------------------------------------------
# Roda no R os mesmos exemplos que o agrostat analisa e grava os resultados em
# referencias_R.json (na sua pasta pessoal, o "~" do R). Esse arquivo vira teste
# automático: o motor em Python precisa bater com o R em cada número.
#
# Como usar: abra no RStudio e clique em "Source" (Ctrl+Shift+S).
# Na primeira vez instala os pacotes que faltarem (1 a 3 minutos). Precisa de internet.
# =============================================================================

pacotes <- c("jsonlite", "emmeans", "multcomp", "car", "drc", "ExpDes.pt", "ScottKnott")
faltam <- pacotes[!vapply(pacotes, requireNamespace, logical(1), quietly = TRUE)]
if (length(faltam)) install.packages(faltam, repos = "https://cloud.r-project.org")
suppressPackageStartupMessages({
  library(jsonlite); library(emmeans); library(multcomp); library(car); library(drc)
})
options(contrasts = c("contr.treatment", "contr.poly"))

SHA <- "b6c0244549024fe44a51196105cc4714e339dbae"
BASE <- paste0("https://raw.githubusercontent.com/pipe203/estatistica-agronomica/", SHA, "/exemplos/")

ler <- function(nome) {
  arq <- tempfile(fileext = ".csv")
  download.file(paste0(BASE, nome), arq, mode = "wb", quiet = TRUE)
  read.csv(arq, fileEncoding = "UTF-8", stringsAsFactors = FALSE)
}

# Cada bloco roda isolado: se um pacote falhar, o erro vai para o JSON e o resto continua.
seguro <- function(expr) tryCatch(expr, error = function(e) list(erro = conditionMessage(e)))

tabela_aov <- function(m) {
  t <- if (inherits(m, "aov")) summary(m)[[1]] else anova(m)
  data.frame(fonte = trimws(rownames(t)), gl = t[["Df"]], sq = t[["Sum Sq"]],
             qm = t[["Mean Sq"]], f = t[["F value"]], p = t[["Pr(>F)"]])
}

pares_emm <- function(emm, adjust) {
  s <- as.data.frame(summary(pairs(emm, adjust = adjust), infer = c(TRUE, TRUE)))
  names(s)[names(s) %in% c("lower.CL", "asymp.LCL")] <- "li"
  names(s)[names(s) %in% c("upper.CL", "asymp.UCL")] <- "ls"
  names(s)[names(s) %in% c("p.value")] <- "p"
  s
}

medias_emm <- function(emm, type = "link") {
  s <- as.data.frame(summary(emm, type = type))
  names(s)[names(s) %in% c("lower.CL", "asymp.LCL")] <- "li"
  names(s)[names(s) %in% c("upper.CL", "asymp.UCL")] <- "ls"
  s
}

saida <- list(
  gerado_em = format(Sys.time(), "%Y-%m-%d %H:%M:%S %z"),
  commit_exemplos = SHA,
  versoes = lapply(setNames(pacotes, pacotes), function(p) as.character(packageVersion(p))),
  r = R.version.string
)

# ----------------------------------------------------------------------------- 1. fatorial em DBC
saida$fatorial_dbc <- seguro({
  d <- ler("fatorial_dbc.csv")
  for (v in c("formulacao", "regime", "bloco")) d[[v]] <- factor(d[[v]])
  m <- aov(ms_parte_aerea ~ bloco + formulacao * regime, data = d)
  list(
    anova = tabela_aov(m),
    tukey_formulacao_dentro_regime = pares_emm(emmeans(m, ~ formulacao | regime), "tukey"),
    tukey_regime_dentro_formulacao = pares_emm(emmeans(m, ~ regime | formulacao), "tukey"),
    medias_formulacao = medias_emm(emmeans(m, ~ formulacao)),
    expdes = capture.output(ExpDes.pt::fat2.dbc(d$formulacao, d$regime, d$bloco, d$ms_parte_aerea,
                                                 quali = c(TRUE, TRUE), mcomp = "tukey",
                                                 fac.names = c("formulacao", "regime")))
  )
})

# ----------------------------------------------------------------------------- 2. Dunnett
saida$dunnett_dbc <- seguro({
  d <- ler("dunnett_dbc.csv")
  d$bloco <- factor(d$bloco)
  d$tratamento <- relevel(factor(d$tratamento), ref = "Testemunha")
  m <- aov(ms_g ~ bloco + tratamento, data = d)
  set.seed(20261128)
  g <- glht(m, linfct = mcp(tratamento = "Dunnett"))
  s <- summary(g)
  ci <- confint(g, level = 0.95)
  list(
    anova = tabela_aov(m),
    contraste = names(s$test$coefficients),
    estimativa = unname(s$test$coefficients),
    ep = unname(s$test$sigma),
    p = unname(s$test$pvalues),
    li = unname(ci$confint[, "lwr"]),
    ls = unname(ci$confint[, "upr"]),
    valor_critico = unname(attr(ci$confint, "calpha"))
  )
})

# ----------------------------------------------------------------------------- 3. ANCOVA em DBC
saida$ancova_dbc <- seguro({
  d <- ler("ancova_dbc.csv")
  d$bloco <- factor(d$bloco); d$formulacao <- factor(d$formulacao)
  m <- lm(ms_g ~ bloco + formulacao + altura_inicial_cm, data = d)
  a2 <- Anova(m, type = 2)
  par <- anova(m, lm(ms_g ~ bloco + formulacao * altura_inicial_cm, data = d))
  sem <- anova(lm(ms_g ~ bloco + formulacao, data = d))
  cov_trat <- anova(lm(altura_inicial_cm ~ bloco + formulacao, data = d))
  emm <- emmeans(m, ~ formulacao)
  list(
    anova_tipo2 = data.frame(fonte = rownames(a2), gl = a2$Df, sq = a2$`Sum Sq`, f = a2$`F value`,
                             p = a2$`Pr(>F)`),
    coef_covariavel = unname(coef(m)["altura_inicial_cm"]),
    ep_covariavel = unname(summary(m)$coefficients["altura_inicial_cm", "Std. Error"]),
    qm_residuo = summary(m)$sigma^2,
    gl_residuo = m$df.residual,
    qm_residuo_sem_covariavel = sem["Residuals", "Mean Sq"],
    paralelismo_p = par$`Pr(>F)`[2],
    tratamento_na_covariavel_p = cov_trat["formulacao", "Pr(>F)"],
    medias_ajustadas = medias_emm(emm),
    tukey = pares_emm(emm, "tukey")
  )
})

# ----------------------------------------------------------------------------- 4. doses: regressão na ANOVA
saida$doses_dbc <- seguro({
  d <- ler("doses_dbc.csv")
  d$bloco <- factor(d$bloco); d$dosef <- factor(d$dose_mL_L); d$x <- d$dose_mL_L
  m <- lm(ms_g ~ bloco + x + I(x^2) + I(x^3) + dosef, data = d)   # sequencial: linear, quadr., cúbico, desvios
  dec <- anova(m)
  med <- aggregate(ms_g ~ dose_mL_L, data = d, FUN = mean)
  n <- nrow(d) / nrow(med)
  qm <- dec["Residuals", "Mean Sq"]; gl <- dec["Residuals", "Df"]
  V <- cbind(1, med$dose_mL_L, med$dose_mL_L^2)
  b <- setNames(qr.solve(V, med$ms_g), c("b0", "b1", "b2"))
  vc <- qm * solve(n * crossprod(V)); dimnames(vc) <- list(names(b), names(b))
  tec <- deltaMethod(b, "-b1/(2*b2)", vcov. = vc)
  eco <- deltaMethod(b, "(0.8/2.5 - b1)/(2*b2)", vcov. = vc)
  tq <- qt(0.975, gl)
  list(
    decomposicao = data.frame(fonte = rownames(dec), gl = dec$Df, sq = dec$`Sum Sq`, f = dec$`F value`,
                              p = dec$`Pr(>F)`),
    coef_quadratico = as.list(b),
    met = list(x = tec$Estimate, ep = tec$SE, li = tec$Estimate - tq * tec$SE, ls = tec$Estimate + tq * tec$SE),
    mee = list(x = eco$Estimate, ep = eco$SE, li = eco$Estimate - tq * eco$SE, ls = eco$Estimate + tq * eco$SE)
  )
})

# ----------------------------------------------------------------------------- 5. GLM binomial (germinação)
saida$germinacao <- seguro({
  d <- ler("germinacao.csv")
  d$bloco <- factor(d$bloco); d$substrato <- factor(d$substrato)
  m <- glm(cbind(germinadas, semeadas - germinadas) ~ bloco + substrato, family = binomial, data = d)
  mq <- update(m, family = quasibinomial)
  lr <- Anova(m, type = 2, test = "LR")
  list(
    desvio = deviance(m), gl_residuo = df.residual(m),
    dispersao_pearson = sum(residuals(m, type = "pearson")^2) / df.residual(m),
    lr_substrato = list(estatistica = lr["substrato", "LR Chisq"], gl = lr["substrato", "Df"],
                        p = lr["substrato", "Pr(>Chisq)"]),
    f_quasi_substrato = seguro({
      fq <- as.data.frame(Anova(mq, type = 2, test = "F"))
      list(f = fq["substrato", grep("^F", names(fq))[1]], p = fq["substrato", "Pr(>F)"])
    }),
    prob = medias_emm(emmeans(m, ~ substrato), type = "response"),
    pares_logito = pares_emm(emmeans(m, ~ substrato), "tukey")
  )
})

# ----------------------------------------------------------------------------- 6. Scott-Knott (dados simulados aqui)
saida$scott_knott <- seguro({
  set.seed(2026)
  mu <- c(10, 10.4, 11, 14, 14.5, 18, 18.3, 18.8)
  d <- expand.grid(trat = paste0("T", 1:8), bloco = paste0("B", 1:4), stringsAsFactors = FALSE)
  d$y <- round(mu[as.integer(sub("T", "", d$trat))] + c(-1, 0, 0.5, 0.5)[as.integer(sub("B", "", d$bloco))] +
               rnorm(nrow(d), 0, 1), 2)
  d$trat <- factor(d$trat); d$bloco <- factor(d$bloco)
  m <- aov(y ~ bloco + trat, data = d)
  sk <- ScottKnott::SK(m, which = "trat", sig.level = 0.05)
  list(
    dados = d,
    anova = tabela_aov(m),
    scottknott = capture.output(summary(sk)),
    expdes = capture.output(ExpDes.pt::dbc(d$trat, d$bloco, d$y, quali = TRUE, mcomp = "sk"))
  )
})

# ----------------------------------------------------------------------------- 7. log-logístico 4p (drc)
saida$ll4 <- seguro({
  set.seed(7)
  dose <- rep(c(0, 0.25, 0.5, 1, 2, 4, 8, 16), each = 4)
  y <- round(5 + (100 - 5) / (1 + exp(2 * (log(pmax(dose, 1e-9)) - log(1.5)))) + rnorm(length(dose), 0, 4), 2)
  y[dose == 0] <- round(100 + rnorm(4, 0, 4), 2)
  d <- data.frame(dose, y)
  m <- drm(y ~ dose, data = d, fct = LL.4(names = c("b", "c", "d", "e")))
  cf <- summary(m)$coefficients
  ed <- ED(m, c(10, 50, 90), interval = "delta", display = FALSE)
  list(
    dados = d,
    parametros = as.list(setNames(cf[, "Estimate"], sub(":.*", "", rownames(cf)))),
    ep = as.list(setNames(cf[, "Std. Error"], sub(":.*", "", rownames(cf)))),
    ed = data.frame(p = c(10, 50, 90), estimativa = ed[, "Estimate"], ep = ed[, "Std. Error"],
                    li = ed[, "Lower"], ls = ed[, "Upper"]),
    gl = df.residual(m)
  )
})

# ----------------------------------------------------------------------------- 8. linear-platô (nls)
saida$linear_plato <- seguro({
  set.seed(11)
  x <- rep(c(0, 30, 60, 90, 120, 150, 180), each = 4)
  y <- round(2 + 0.03 * pmin(x, 95) + rnorm(length(x), 0, 0.15), 3)
  d <- data.frame(x, y)
  m <- nls(y ~ a + b * pmin(x, x0), data = d, start = list(a = 2, b = 0.03, x0 = 100),
           algorithm = "port")
  cf <- summary(m)$coefficients
  list(dados = d, parametros = as.list(cf[, "Estimate"]), ep = as.list(cf[, "Std. Error"]),
       gl = df.residual(m), rmse = summary(m)$sigma)
})

# ----------------------------------------------------------------------------- 9. DBC com parcelas perdidas
saida$perdida_dbc <- seguro({
  d <- ler("perdida_dbc.csv")
  d$bloco <- factor(d$bloco)
  d$tratamento <- relevel(factor(d$tratamento), ref = "Testemunha")
  m <- lm(ms_g ~ bloco + tratamento, data = d)          # as linhas sem dado saem do ajuste
  a2 <- Anova(m, type = 2)
  emm <- emmeans(m, ~ tratamento)
  set.seed(20261128)
  g <- glht(m, linfct = mcp(tratamento = "Dunnett"))
  s <- summary(g)
  ci <- confint(g)
  list(
    anova_tipo2 = data.frame(fonte = rownames(a2), gl = a2$Df, sq = a2$`Sum Sq`, f = a2$`F value`, p = a2$`Pr(>F)`),
    medias_ajustadas = medias_emm(emm),
    tukey = pares_emm(emm, "tukey"),
    dunnett = list(contraste = names(s$test$coefficients), estimativa = unname(s$test$coefficients),
                   p = unname(s$test$pvalues), li = unname(ci$confint[, "lwr"]), ls = unname(ci$confint[, "upr"]))
  )
})

saida$sessao <- capture.output(sessionInfo())

destino <- file.path(path.expand("~"), "referencias_R.json")
write_json(saida, destino, auto_unbox = TRUE, digits = NA, pretty = TRUE, dataframe = "rows")
erros <- names(saida)[vapply(saida, function(x) is.list(x) && !is.null(x$erro), logical(1))]
cat("\nPronto. Arquivo gravado em:\n  ", normalizePath(destino), "\n")
if (length(erros)) cat("Blocos com erro (o resto saiu normal):", paste(erros, collapse = ", "), "\n")
cat("Envie esse arquivo de volta na conversa.\n")
