# estatistica-agronomica (agrostat)

Motor de análise de experimentos agronômicos usado pela skill **analise-estatistica-e-comunicacao** do Claude.
Depende só de `numpy`, `scipy`, `pandas` e `matplotlib`, então roda em qualquer ambiente Python sem instalar nada.

## O que faz

| Área | Conteúdo |
|------|----------|
| ANOVA (dados balanceados) | DIC, DBC, DQL, fatorial 2–3 fatores (DIC/DBC), fatorial + tratamento adicional, parcela subdividida (DBC/DIC), faixas — cada efeito testado contra o erro correto |
| Comparações | Tukey, Dunnett (bilateral, valor crítico exato), Scott-Knott, contrastes com teste de ortogonalidade, letras pelo algoritmo inserir-absorver |
| Interação | Desdobramento com o erro certo (erro combinado de Satterthwaite na subdividida) |
| Fatores quantitativos | Regressão polinomial dentro da ANOVA (linear, quadrático, cúbico, desvios), escolha do grau, dose de máxima eficiência técnica e econômica com IC (delta), linear-platô, log-logístico 4p (ED50/EDp) |
| Contagens e proporções | GLM binomial (germinação) e Poisson (contagens, com offset) com bloco fixo, quasi para superdispersão, médias na escala da resposta |
| Covariável | ANCOVA com SQ tipo II, médias ajustadas (como `emmeans`), Tukey-Kramer, teste de paralelismo das retas, teste do tratamento sobre a covariável, redução da variância residual |
| Diagnóstico (gráfico primeiro) | QQ-plot com envelope simulado de Atkinson (999 simulações) e limite de pontos fora compatível com o acaso; resíduos vs. ajustados com ρ de Spearman para funil; lineup de 20 painéis (o real escondido entre simulados); half-normal com envelope para GLM, separando super e subdispersão. Shapiro-Wilk, Levene e não aditividade de Tukey como complemento, conforme o perfil de destino; Bartlett fora do relatório (sensível a não normalidade) |
| Precisão | EPD (erro-padrão da diferença) na nota das tabelas; gráfico de estimação (dados em cima, diferença para a testemunha com IC e curva de compatibilidade embaixo) |
| Incremento | Com `controle`: variação percentual de cada nível em relação ao controle (controle = 0%), com IC simultâneo de Fieller para a razão de médias (crítico de Dunnett: exclui 0% exatamente quando o Dunnett é significativo); um painel por nível do outro fator quando a interação é significativa |
| Parcelas perdidas | DIC e DBC com plantas mortas ou células vazias: SQ tipo II, médias ajustadas para blocos (como o emmeans), Tukey-Kramer, Dunnett exato com correlações desiguais (t multivariada, como o multcomp), incremento com Fieller; tratamento sem nenhuma planta sai com alerta. Ativado automaticamente quando há perdas |
| Planejamento | Repetições necessárias pelo CV (t não central exato), diferença mínima detectável |
| Saída | `relatorio.md` (resumo em frases com efeito + IC + p, tabelas, texto de métodos), `resultados.json`, figuras 300 dpi (pontos + média + IC95%, vírgula decimal, paleta para daltônicos), `analise_r.R` para conferência |

## Uso

```bash
python -m agrostat --config exemplos/fatorial_dbc.json --saida resultados/
```

```json
{
  "dados": "fatorial_dbc.csv",
  "delineamento": "fatorial",
  "resposta": "ms_parte_aerea",
  "fatores": ["formulacao", "regime"],
  "bloco": "bloco",
  "comparacao": "auto",
  "unidade": "g planta⁻¹",
  "rotulo": "Massa seca da parte aérea (g planta⁻¹)",
  "unidade_experimental": "um vaso de 5 L com duas plantas",
  "perfil": "tcc"
}
```

`delineamento`: `dic`, `dbc`, `dql`, `fatorial`, `fatorial_adicional`, `subdividida`, `faixas`, `glm`, `ll4`, `linear_plato`.
`comparacao`: `auto` (Dunnett se houver `controle`; Scott-Knott com ≥ 8 níveis; senão Tukey), `tukey`, `scott-knott`, `dunnett`.
Outras chaves: `quantitativos` (lista de fatores tratados por regressão), `controle`, `adicional`, `parcela`/`subparcela`,
`precos` (`{"insumo": Px, "produto": Py}` para dose econômica), `limiar_relevancia`, `alfa`, `perfil`
(`tcc`, `pab`, `asa-cssa-sssa`, `jas`, `embrapa`, `divulgacao`), `familia`/`sucessos`/`total`/`contagem`/`exposicao` (GLM),
`dose`/`ed` (curvas), `covariavel` (ANCOVA em DIC/DBC), `sep`/`decimal` (CSV), `planilha` (Excel).

## Ecossistema

Guia de uso das skills, do motor e do site: [`docs/COMO_USAR.md`](docs/COMO_USAR.md). Material de consulta da skill: `docs/skill/`. Modelo editorial do site-relatório (capa com gráfico, leitura em camadas, gráficos SVG nativos com modo escuro, PDF): `site/`.

## Validação

`python -m pytest validacao -q` — 83 testes, quatro níveis de referência:

1. **Resultados publicados**: ANOVA e Tukey do conjunto `PlantGrowth` idênticos à saída do R (`aov`, `TukeyHSD`);
   valores críticos de Tukey e Dunnett iguais às tabelas impressas; F, p, erro-padrão e partição das letras iguais aos
   exemplos resolvidos do DSFAIR (Mead 1993 DIC, Clewer & Scarisbrick 2001 DBC, Gomez & Gomez 1984 fatorial e parcela
   subdividida com erro combinado de Satterthwaite) e do agridat (Bridges 1989, quadrado latino). Os dados do DSFAIR
   (CC BY-NC) não são redistribuídos: o teste os busca num commit fixado e é pulado sem rede.
2. **Implementações independentes**: fórmulas clássicas de livro (DBC, DQL, fatorial, parcela subdividida, faixas,
   fatorial + adicional, ANCOVA em DIC e DBC com EPD de Tukey-Kramer), polinômios ortogonais, `scipy.stats.tukey_hsd` e `scipy.stats.dunnett`, GLM contra
   maximização direta da verossimilhança, não aditividade contra regressão.
3. **Gabarito do R** (`validacao/oraculo_R/`): o script `gerar_referencias.R` roda os exemplos no R 4.5 e grava
   `referencias_R.json`; o teste exige o mesmo número do agrostat em cada item:
   - fatorial em DBC: ANOVA (`aov`), Tukey de cada fator dentro do outro (`emmeans`), CV igual ao do `ExpDes.pt`;
   - Dunnett: estimativas, IC e p do `multcomp::glht` (valor crítico exato);
   - ANCOVA: SQ tipo II (`car::Anova`), coeficiente e EP da covariável, paralelismo, médias ajustadas e Tukey-Kramer
     (`emmeans`);
   - regressão na ANOVA: decomposição sequencial, coeficientes, máxima eficiência técnica e econômica com IC
     (`car::deltaMethod`);
   - GLM binomial: desvio, dispersão, razão de verossimilhança, probabilidades com IC e razões de chances (`emmeans`);
   - Scott-Knott: grupos iguais aos do `ScottKnott` e do `ExpDes.pt`;
   - log-logístico 4p: parâmetros, EP e ED10/50/90 com IC do `drc` (EP pela Hessiana observada, como o drc);
   - linear-platô: parâmetros e EP do `nls`.

   As tolerâncias seguem a precisão do próprio R (o `glm` para em 1e-8; o `qtukey` itera até ~1e-8; o `optim` do drc
   para antes do agrostat), com a justificativa escrita em cada teste.
4. **Propriedades e recuperação de parâmetros**: Scott-Knott, letras, dose ótima, ED50, linear-platô, tabela de repetições,
   calibração do envelope (≈ 5% de pontos fora sob o modelo correto) e poder contra assimetria, lineup, half-normal com
   super e subdispersão, e o conteúdo dos relatórios dos exemplos.

## O que não faz (use o script R gerado em `agrostat.script_r`)

Parcela perdida em fatorial, subdividida, faixas e DQL, modelos mistos (efeito aleatório), GLMM, medidas repetidas no tempo com
estrutura de correlação, análise conjunta de vários ambientes, modelos espaciais, regressão beta e ordinal.
O motor recusa dados desbalanceados e subamostras tratadas como repetição em vez de produzir um resultado errado.

Licença MIT.
