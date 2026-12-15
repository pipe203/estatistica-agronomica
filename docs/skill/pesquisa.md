# Protocolo de pesquisa e incorporação

> Como a skill evolui sem inchar. Use quando o usuário pedir "pesquise pulos do gato sobre X", quando aparecer um tipo
> de análise que a skill não cobre, ou numa revisão periódica.

## 1. Onde procurar (nesta ordem)

1. **Diretrizes de periódicos**: diretrizes estatísticas da ASA-CSSA-SSSA (Agronomy Journal, Crop Science, SSSAJ),
   Journal of Agricultural Science, Pesquisa Agropecuária Brasileira.
2. **Artigos metodológicos em agronomia**: Piepho e colaboradores (Universidade de Hohenheim), Journal of Agronomy and
   Crop Science, Agronomy Journal, Crop Science, Field Crops Research, Plant Methods, Biometrical Journal, JABES.
3. **Cursos e livros de referência**: DSFAIR (Schmidt), Stroup (*Generalized Linear Mixed Models*), Milliken & Johnson,
   Gomez & Gomez, Pimentel-Gomes, Banzatto & Kronka.
4. **Documentação de pacotes R de referência**: emmeans, multcomp, glmmTMB, DHARMa, drc, hnp, agricolae, ExpDes.pt, metan.

Use os conectores de literatura disponíveis (busca de artigos científicos, PubMed) e a busca na web. Leia o artigo ou a
vinheta, não só o resumo.

## 2. Critério para entrar (os quatro precisam ser verdadeiros)

1. Fonte revisada por pares, diretriz de periódico ou referência canônica.
2. Muda uma decisão, um número ou uma figura em ensaios agronômicos típicos (vaso, campo, laboratório).
3. Tem referência para validar: pacote R, exemplo resolvido publicado ou fórmula fechada.
4. Não duplica o que já está no catálogo (`pulos-do-gato.md`).

## 3. Onde entra

| Natureza | Destino | Exigência |
|---|---|---|
| Cálculo (teste, intervalo, modelo, gráfico) | Motor `agrostat` | Teste em `validacao/` contra a referência; versão nova; SHA novo na skill |
| Orientação de julgamento (quando usar, como relatar) | Arquivo em `docs/skill/` | Até ~300 linhas por arquivo |
| Mudança no fluxo de toda análise (Portão, regras) | `SKILL.md` principal | Manter abaixo de 500 linhas; se passar, mover algo para `docs/skill/` |

Sempre registrar no catálogo: o que é, por que importa, fonte, destino, versão.

## 4. Licenças

Código GPL (ExpDes, AgroR, hnp) é gabarito e fonte de ideias, nunca copiado: implemente a partir do artigo. Dados CC BY-NC
(DSFAIR) não entram no repositório: o teste os baixa num commit fixado. MIT e Apache-2.0 podem ser usados com atribuição.

## 5. Entrega ao usuário

Lista curta: o que muda na prática, a fonte, onde entrou e a versão. Depois, o cartão de atualização da skill com o SHA
novo e a contagem de testes.
