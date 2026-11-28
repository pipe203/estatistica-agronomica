# Catálogo de pulos do gato

> Registro de cada técnica incorporada ou a incorporar: o que é, de onde veio, onde está e em que versão. Atualize ao
> incorporar algo novo (protocolo em `pesquisa.md`). Status: **motor** (código validado), **skill** (orientação),
> **pendente** (pesquisado, ainda não implementado), **a pesquisar**.

## Incorporados

| Pulo do gato | Por que importa | Fonte | Onde | Versão |
|---|---|---|---|---|
| QQ-plot com envelope simulado | Mostra quanto o QQ oscila por acaso com o mesmo n e delineamento | Atkinson (1985); Kozak & Piepho (2018) | motor | 1.1.0 |
| Lineup (real escondido entre 19 simulados) | Separa padrão real de ruído nos resíduos | Buja et al. (2009) | motor + skill §3 | 1.1.0 |
| Half-normal com envelope no GLM | Separa super de subdispersão | Moral, Hinde & Demétrio (2017), pacote hnp | motor | 1.1.0 |
| Bartlett fora; Shapiro só como complemento | Pré-testes distorcem o erro tipo I | Zimmerman (2004); Rochon et al. (2012) | skill §3 | 1.1.0 |
| EPD na nota da tabela | É o que governa as comparações | prática de relato (ASA-CSSA-SSSA) | motor | 1.1.0 |
| Gráfico de estimação | Tamanho do efeito e incerteza, não só p | Ho et al. (2019) | motor | 1.1.0 |
| ANCOVA com covariável pré-tratamento | Reduz o QM do erro (69% no exemplo) | Milliken & Johnson (2002) | motor + docs §4.12 | 1.1.0 |
| EP do log-logístico pela Hessiana observada | Igual ao drc, que revisores usam | Ritz et al. (2015), drc | motor | 1.1.1 |
| Gráfico de incremento (controle = 0%) com IC de Fieller | Comunica ganho relativo sem esconder a incerteza | orientador do TCC; Fieller (1954); Dilba et al. (2006) | motor + docs §9.5 | 1.2.0 |
| Parcelas perdidas em DIC e DBC (médias ajustadas, Tukey-Kramer, Dunnett exato com correlações desiguais, incremento com Fieller) | Planta morta é a regra; antes o motor recusava | Yates (1933); Gomez & Gomez (1984, cap. 7); Hothorn et al. (2008), multcomp | motor | 1.3.0 |
| Erro combinado de Satterthwaite na subdividida | Comparações de A dentro de B com o erro certo | Gomez & Gomez (1984); DSFAIR | motor | 1.0.0 |
| Dose de máxima eficiência técnica e econômica com IC (método delta) | Recomendação com incerteza | car::deltaMethod | motor | 1.0.0 |
| Armadilhas da planilha (número que virou data; bloco dentro do fator; códigos concatenados; ordem de coleta; vaso fora da curva) | A limpeza automática não pega | ensaios de canola 2026 | skill §1.1 | — |
| Razão alométrica testada no log ou por ANCOVA | Razões têm variância dependente do denominador | Packard & Boardman (1988) | docs §9.5 | — |
| Boxplot com n ≤ 10 substituído por pontos + média + IC | Quartis de 5 pontos enganam | Weissgerber et al. (2015) | docs §9.5 | — |

## Pendentes (ordem de prioridade)

| Pulo do gato | Por que importa | Fonte de partida | Destino |
|---|---|---|---|
| Parcela perdida em fatorial, subdividida e DQL (SQ tipo III, médias ajustadas por célula) | DIC e DBC já resolvidos na 1.3.0 | Searle et al. (1980); emmeans | motor 1.4 |
| Faltante × zero (planta sem síliqua) e modelos de duas partes (hurdle, Tweedie) | Vazio que é zero muda a análise | Mullahy (1986); glmmTMB | motor |
| Incremento em escala log (razão de médias geométricas) no relatório | Produção sob estresse é assimétrica | — | motor |
| Diferença mínima detectável e acurácia seletiva | Diz se o ensaio tinha como detectar o efeito | Resende & Duarte (2007) | motor + docs §5 |
| Comparações com o melhor (MCB de Hsu) e probabilidade de ser o melhor | Ranking e pódio com incerteza | Hsu (1996) | motor |
| Análise espacial (linha-coluna, P-splines) | Casa de vegetação com gradiente de bancada | Rodríguez-Álvarez et al. (2018), SpATS | script R |
| Bayesiano: probabilidade de o produto compensar | Decisão econômica direta | brms; Piepho (artigos aplicados) | docs |
| Fatorial triplo e parcela subsubdividida | Ensaios Pilzer/Bionnova | Gomez & Gomez (1984) | motor |
| AACPD (área abaixo da curva de progresso) | Fitopatologia (mestrado) | Madden et al. (2007) | motor |
| Box-Cox com retrotransformação | Escolha de escala com critério | Box & Cox (1964) | motor |
| Croqui sorteado com semente | Casualização reprodutível | — | motor |
