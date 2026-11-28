# Dados de referência

## bridges_cucumber_clemson.csv

Subconjunto `loc == "Clemson"` do conjunto `bridges.cucumber` do pacote R **agridat** (versão 1.27),
quadrado latino 4 × 4 com cultivares de pepino.

- Fonte original: Bridges, W. C. (1989). Analysis of a plant breeding experiment with heterogeneous
  variances using mixed model equations. *Applications of Mixed Models in Agriculture and Related
  Disciplines*, Southern Cooperative Series Bulletin 343, p. 145–151.
- Distribuído no agridat sob a licença MIT:

```
MIT License

Copyright (c) 2025 agridat authors

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
associated documentation files (the "Software"), to deal in the Software without restriction,
including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense,
and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so,
subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial
portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT
LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN
NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

## Dados do DSFAIR (não incluídos)

Os testes de `test_referencias_publicadas.py` também usam quatro conjuntos do projeto DSFAIR
(Paul Schmidt, <https://github.com/SchmidtPaul/dsfair_quarto>), cuja licença (CC BY-NC) não permite
redistribuição aqui. O teste busca os arquivos no commit fixado `73ca31890967d26bf45a4d9f4bf70e4779f8d891`
e os guarda em `~/.cache/agrostat/dsfair`; sem rede, esses testes são pulados. Para apontar uma cópia
local, defina `AGROSTAT_DSFAIR=/caminho/para/dsfair_quarto/data`.
