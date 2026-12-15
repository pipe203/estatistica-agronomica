# Seção 9 — Relato técnico

> Parte da skill `analise-estatistica-e-comunicacao`, carregada sob demanda. A numeração das seções é a mesma da skill.

### 9.1 Métodos: parágrafo-modelo

> O experimento foi conduzido em [casa de vegetação/campo/laboratório], em delineamento [em blocos casualizados], com [k] tratamentos e [r] repetições, totalizando [N] unidades experimentais; cada unidade foi [um vaso de X L com Y plantas]. [Blocagem: os blocos corresponderam a ___]. A variável [___] foi analisada por [modelo linear misto], com [tratamento] como efeito fixo e [bloco] como efeito aleatório; os graus de liberdade foram aproximados por Kenward-Roger. [Contagens foram modeladas com distribuição binomial negativa; a germinação, com distribuição binomial.] Os pressupostos foram avaliados graficamente, pelo gráfico quantil-quantil dos resíduos padronizados com envelope simulado de 95% (Atkinson, 1985) e pelo gráfico de resíduos vs. valores ajustados[, complementados pelos testes de Shapiro-Wilk e de Levene na versão de Brown-Forsythe]. [A [altura inicial das plantas], medida antes da aplicação dos tratamentos, foi incluída como covariável; verificado o paralelismo das retas, as médias foram ajustadas para o valor médio da covariável e comparadas pelo teste de Tukey-Kramer.] As médias foram comparadas pelo teste de [Tukey/Dunnett/Scott-Knott] (α = 0,05), a partir das médias marginais estimadas; o fator [dose] foi analisado por regressão, com a escolha do modelo baseada em [plausibilidade biológica, falta de ajuste e AIC]. As análises foram realizadas no R [versão] com os pacotes [___].

### 9.2 Resultados: frase-modelo

> A aplicação de [X] aumentou [a massa seca da parte aérea] em **[2,4] g planta⁻¹** (IC95%: [0,8] a [4,0]; **+[18]%** em relação à testemunha; F([4], [12]) = [5,3]; p = [0,011]).

Para resultado nulo:

> Não foi detectada diferença em [variável] entre [A] e [B] (diferença: [0,3] g planta⁻¹; IC95%: [−1,9] a [2,5]; p = [0,78]). O intervalo não exclui efeitos de até [2,5] g planta⁻¹ ([~19]% da média), portanto o experimento não permite afirmar ausência de efeito relevante.

### 9.3 Regras de formatação

- p exato com 2–3 casas (p = 0,034); abaixo de 0,001 → p < 0,001. Nunca "p = 0,000".
- Estatística do teste com GL: F(gl₁, gl₂), t(gl), χ²(gl).
- Erro-padrão sempre acompanhado dos GL em que se baseia ("EP com 20 GL do resíduo").
- Hierarquia do modelo: com interação, mantenha os efeitos principais; com termo quadrático, mantenha o linear.
- Decimais coerentes com a precisão da medida, iguais em toda a tabela.
- Barras de erro: dizer se são **EP, DP ou IC95%**. EP não indica significância por sobreposição.
- Unidades no SI e notação agronômica (kg ha⁻¹, g planta⁻¹, mg kg⁻¹, dag kg⁻¹ quando a norma pedir).
- Vírgula decimal em textos em português; ponto em inglês.
- Linguagem: "os dados são consistentes com", "sustentam"; nunca "provam" ou "confirmam".
- Banidos: "marginalmente significativo", "altamente significativo" como indicador de tamanho, "não houve efeito" com IC largo. "Tendência" só quando o perfil de destino aceita (Seção 9.7) e sempre com o IC ao lado.

### 9.4 Tabela padrão (experimentação)

| Tratamento | Variável 1 (unidade) | Variável 2 (unidade) |
|------------|----------------------|----------------------|
| T1 | 12,4 ± 0,8 a | ... |
| T2 | 10,1 ± 0,7 b | ... |
| **CV (%)** | 11,2 | ... |
| **p (F)** | 0,004 | ... |

*Nota*: médias ± EP (n = r repetições); EPD = [0,9] ([12] GL do resíduo). Médias seguidas da mesma letra na coluna não diferem pelo teste de Tukey (α = 0,05). Para fatores quantitativos, substitua as letras pela equação ajustada e pelo R²/RMSE.

O EPD (erro-padrão da diferença, √(2·QM/r)) é o que governa as comparações: com ele o leitor refaz qualquer contraste. Na ANCOVA, informe o EPD médio e diga que cada par tem o seu.

### 9.5 Figuras

- Mostrar **os pontos individuais** (ou distribuição) + média + IC. Evitar "gráfico dinamite" (barra + EP) com n pequeno.
- Fator quantitativo: pontos + curva + equação.
- Interação: gráfico de linhas por nível do segundo fator.
- Diferenças em relação à testemunha: **gráfico de estimação** (Ho et al., 2019). Em cima, os dados de cada tratamento; embaixo, a diferença para a testemunha com IC e a curva de compatibilidade, com linhas no zero e no limiar de relevância. Mostra o tamanho do efeito e a incerteza, não só se passou de 0,05.
- Covariável: médias ajustadas com IC sobre os pontos brutos, e a legenda diz que os pontos não são ajustados.
- **Incremento em relação ao controle** (controle = 0%, barras com a variação percentual): é o gráfico que melhor comunica bioinsumo, adubação ou manejo contra testemunha. **Nunca sem IC**: com variância alta, +112% pode ser compatível com 0%. IC de Fieller para a razão de médias com o crítico de Dunnett (exclui 0% exatamente quando o Dunnett é significativo); barras cujo IC cruza 0% ficam claras. Com interação significativa, um painel por nível do outro fator. Resposta assimétrica com variância crescente (produção sob estresse): escala log e razão de médias geométricas.
- Razões como raiz:parte aérea: ótimas para descrever, ruins para testar. Teste o log da razão ou faça ANCOVA da raiz com a parte aérea como covariável, em escala log.
- Boxplot com n ≤ 10 por grupo engana (quartis de 5 pontos). Mostre os pontos + média + IC.
- Eixo y começando em zero para barras; sem eixo truncado que transforma 3% em "o dobro"; sem eixo y duplo; paleta acessível para daltônicos; ≥ 300 dpi para publicação.

### 9.6 Checklist antes de entregar

- [ ] Delineamento, unidade experimental e n por tratamento declarados
- [ ] Modelo corresponde ao delineamento (estratos de erro, efeitos aleatórios)
- [ ] Distribuição adequada ao tipo de resposta
- [ ] Pressupostos checados e relatados, com decisão justificada
- [ ] Efeito em unidades + IC para cada resultado principal
- [ ] Família de comparações e correção declaradas
- [ ] Interação analisada antes dos efeitos principais
- [ ] Doses analisadas por curva, não por letras
- [ ] Resultados nulos com IC e maior efeito não descartado
- [ ] Desvios do plano e análises exploratórias rotulados
- [ ] CV relatado (experimentação)
- [ ] Software, versões e pacotes citados; script reproduz tudo

### 9.7 Perfis por destino

As regras de relato mudam com o destino. Pergunte o destino quando não estiver claro e passe `"perfil"` ao motor.

| Perfil | Tabela de ANOVA | Significância | Letras | Pressupostos | Particularidades |
|--------|-----------------|---------------|--------|--------------|------------------|
| `tcc` (bancas brasileiras) | No corpo do texto | p exato | Sim | Gráfico + Shapiro-Wilk e Levene | CV, parágrafo de métodos completo |
| `pab` (Pesquisa Agropecuária Brasileira) | Conferir as instruções aos autores vigentes | p exato (padrão conservador) | Sim | Gráfico + Shapiro-Wilk e Levene | Confira a norma da revista na submissão; não presuma |
| `asa-cssa-sssa` (Agronomy Journal, Crop Science, SSSAJ) | Anexo | `*`, `**`, `***` para 0,05, 0,01 e 0,001 | Sim | Só o diagnóstico gráfico, descrito no texto | EP ou IC para todos os dados que sustentam conclusões; distinguir unidade experimental e unidade de amostragem; número de locais, anos e repetições |
| `jas` (Journal of Agricultural Science) | Não publicar de rotina | Sem asteriscos; P com três casas | Só com um fator qualitativo e poucos níveis | Só o diagnóstico gráfico | Aceita "tendência" para 0,050 < P < 0,100; EP com GL; fator quantitativo por função de resposta, sem letras; pacote estatístico com versão |
| `embrapa` (relatório técnico, comunicado) | Anexo | p exato | Sim | Só o diagnóstico gráfico | Resumo em quatro linhas no topo; recomendação prática com ressalvas |
| `divulgacao` (YouTube, redes, produtor) | Não | Sem p | Não | Não relatar | Só efeito em unidades + faixa plausível + ressalva (Seção 10) |

---
