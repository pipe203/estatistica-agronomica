# Seção 4 — Módulo agronômico

> Parte da skill `analise-estatistica-e-comunicacao`, carregada sob demanda. A numeração das seções é a mesma da skill.

### 4.1 Unidade experimental em cada ambiente

| Ambiente | Unidade experimental típica | Subamostras (não são repetições) | Blocagem típica |
|----------|-----------------------------|----------------------------------|-----------------|
| Campo | Parcela (descontando bordadura) | Plantas, linhas ou pontos amostrados dentro da parcela | Contra declive, fertilidade, umidade, histórico |
| Casa de vegetação | Vaso (ou bandeja, se o tratamento é aplicado à bandeja) | Plantas no mesmo vaso; folhas da mesma planta | Bancada, distância do exaustor/parede, posição; rodízio de vasos se não houver blocos |
| Laboratório (germinação) | Gerbox/placa/rolo (repetição de 25–50 sementes) | Sementes individuais | Câmara, prateleira, dia de montagem |
| Laboratório (processos) | Corrida/batelada independente (ex.: uma secagem completa) | Leituras repetidas da mesma corrida | Dia, lote de matéria-prima, operador |
| Parcelas com aplicação via pulverizador/irrigação | A faixa ou área que recebe a aplicação independente | — | — |

Se o tratamento foi aplicado a um grupo (ex.: uma solução nutritiva por bancada inteira), **a unidade é o grupo**, e o n é o número de grupos.

### 4.2 Análise de variância clássica × modelo misto

- **Dados balanceados, delineamento simples, resposta contínua**: a ANOVA clássica (`ExpDes.pt`, `agricolae`, `aov`) dá o mesmo resultado que o modelo misto e é aceita sem discussão.
- **Desbalanceamento, parcela perdida, blocos incompletos, medidas repetidas, vários ambientes, resposta não normal**: use **modelo misto** (`lme4::lmer` + `lmerTest`, `glmmTMB`, `nlme`). Estimação REML. GL por **Kenward-Roger** (ou Satterthwaite). Médias e contrastes por `emmeans`.
- **Desbalanceado com fatorial**: soma de quadrados **tipo III** com contrastes de soma zero (`options(contrasts = c("contr.sum","contr.poly"))`), ou testes por `emmeans`/`joint_tests`. Em dados balanceados, os tipos I, II e III coincidem.
- **Parcela perdida**: o modelo misto lida com ela diretamente. A estimativa de parcela perdida por fórmula é recurso histórico e exige ajustar os GL do resíduo.
- **Convenção clássica de planejamento**: experimentos com pelo menos ~20 parcelas e ≥ 10 GL no resíduo (Pimentel-Gomes). Use como verificação mínima, não como substituto do cálculo de poder.

### 4.3 Fatoriais e interação

1. Testar a interação primeiro.
2. **Interação significativa** → desdobramento: estudar A dentro de cada nível de B (e/ou B dentro de A), com o erro correto (em parcela subdividida, o erro combinado com GL de Satterthwaite). Não interpretar efeitos principais isoladamente.
3. **Interação não significativa** → interpretar efeitos principais, mas relatar o IC da interação: "não detectada" ≠ "ausente".
4. Fator quantitativo dentro do fatorial → curva de regressão para cada nível do fator qualitativo; testar se as curvas diferem (paralelismo, intercepto).

### 4.4 Medidas repetidas no tempo

- A mesma unidade medida em várias datas gera correlação. Ajuste um modelo misto com efeito aleatório da unidade e **estrutura de covariância** no tempo: simetria composta (CS), autorregressiva de ordem 1 (AR1, para tempos igualmente espaçados), AR1 contínua (`corCAR1`, espaçamento irregular), não estruturada (poucos tempos, muitos dados). Escolher por AIC/BIC com REML, mantendo os mesmos efeitos fixos.
- Alternativas válidas: resumir cada unidade em um índice (AACPD, taxa de crescimento, inclinação) e analisar o índice com o modelo do delineamento.
- O tempo, quando é quantitativo, entra como curva (crescimento, logística), não como letras entre datas.

### 4.5 Grupos de experimentos (análise conjunta) e G×E

- Analise cada ambiente, verifique a homogeneidade das variâncias residuais e só então faça a análise conjunta. A regra clássica brasileira (maior QM do resíduo / menor QM do resíduo ≤ 7) é heurística. A forma moderna é ajustar **variâncias residuais heterogêneas por ambiente** no modelo misto.
- Interação tratamento × ambiente significativa → resultados por ambiente, ou conclusão condicional ("o produto aumentou X em ambientes sem déficit hídrico; em ambientes com déficit, o efeito não foi detectado").
- Ordenamento de genótipos entre ambientes → estabilidade e adaptabilidade: **Finlay-Wilkinson / Eberhart-Russell**, **AMMI**, **GGE biplot**, **WAASB** (`metan`).
- Afirmações gerais exigem ≥ 2 safras e/ou ≥ 2 locais. Com um ambiente só, restrinja o escopo da conclusão.

### 4.6 Curvas de resposta e doses

- **Polinomial quadrática** `Y = b0 + b1·x + b2·x²`: dose de máxima eficiência técnica `x = −b1 / (2·b2)`; **dose de máxima eficiência econômica** `x = (Px/Py − b1) / (2·b2)`, em que Px = preço da unidade do insumo e Py = preço da unidade do produto. Relate ambas com IC (método delta ou bootstrap) e somente se estiverem dentro da faixa testada.
- **Linear-platô / quadrático-platô**: quando a biologia indica saturação (resposta a nutrientes). Dose crítica = ponto de junção, com IC.
- **Mitscherlich / exponencial assintótico**: lei dos rendimentos decrescentes.
- **Log-logístico de 3–4 parâmetros** (`drc`): ED50/GR50/LD50 com IC. É o padrão para herbicidas, fitotoxicidade e inibição. Compare a potência relativa entre produtos ou populações (fator de resistência = razão de ED50) com IC.
- Sempre: gráfico com **pontos observados** (ou médias ± IC) e curva ajustada, equação, R² **e** RMSE, e o teste de falta de ajuste quando houver repetições por dose.

### 4.7 Germinação e emergência

- Germinação final: **GLMM binomial** com `cbind(germinadas, não germinadas)` por repetição. A repetição (gerbox) entra como efeito aleatório para absorver superdispersão.
- Velocidade: IVG e TMG são descritivos. Para inferência, use modelos de tempo até evento com censura (sementes não germinadas ao fim do teste são censuradas, não "infinito").
- Ensaios curtos com poucas repetições: calcule antes o tamanho de efeito detectável (Seção 5) e diga-o no relato.

### 4.8 Fitossanidade e plantas daninhas

- Severidade (% de área): regressão beta; incidência (doentes/total): binomial; contagens de lesões/insetos/plantas daninhas: Poisson/binomial negativa.
- Notas por escala ordinal: modelo de odds proporcionais.
- Eficácia de controle (% em relação à testemunha, Abbott/Henderson-Tilton): ao relatar, deixe claro que é uma razão derivada e apresente IC (bootstrap). Não faça ANOVA de % de controle sem checar limites e variância.

### 4.9 Avaliação de modelos (preditivos, de simulação, calibração)

- Separar calibração e validação (dados independentes).
- Relatar RMSE, **nRMSE** (classes de Jamieson et al., 1991: < 10% excelente; 10–20% bom; 20–30% razoável; > 30% ruim), viés médio, eficiência de Nash-Sutcliffe (EF), índice d de Willmott e R² (com cautela: R² alto com viés sistemático é ajuste ruim).
- Gráfico observado × simulado com a reta 1:1.

### 4.10 Correlação e análise multivariada

- Correlação entre caracteres: Pearson com IC, matriz com correção FDR se interpretada célula a célula. Correlação ≠ causalidade.
- Análise de trilha: verificar multicolinearidade (VIF, número de condição) antes.
- PCA: variáveis padronizadas quando estão em unidades diferentes; relatar % de variância por componente e cargas. É descritiva e não substitui o teste dos tratamentos.
- Agrupamento (UPGMA, Tocher): relatar distância, método e correlação cofenética.

### 4.11 Dados com estrutura espacial

Campos grandes ou heterogêneos: modelos espaciais (linha-coluna, P-splines com `SpATS`, correlação espacial em `nlme`). Planeje o termo espacial já no delineamento.

### 4.12 Covariável (ANCOVA)

- **Quando usar**: variável medida **antes** dos tratamentos que explica parte da resposta (altura ou massa inicial da muda, estande, teor inicial no solo, peso inicial do animal). O ganho é a redução do QM do resíduo; o motor relata essa redução em %.
- **Quando não usar**: covariável medida depois da aplicação e afetada pelo tratamento (número de folhas na colheita como covariável de massa seca). Ela absorve parte do próprio efeito do tratamento. O motor testa o tratamento sobre a covariável e alerta.
- **Paralelismo**: o ajuste usa uma inclinação comum; teste a interação tratamento × covariável. Retas não paralelas significam que o efeito do tratamento depende do valor da covariável: relate regressões por tratamento ou o efeito em valores escolhidos da covariável, não médias ajustadas.
- **Relato**: SQ tipo II, coeficiente da covariável com EP, médias ajustadas no valor médio da covariável, Tukey-Kramer (cada par tem o seu EPD) e a redução da variância residual.
- Se a covariável já é conhecida antes da instalação, formar blocos com ela costuma render mais que a ANCOVA. A covariável não corrige experimento mal conduzido.

---
