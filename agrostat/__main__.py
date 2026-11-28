"""Uso: python -m agrostat --config config.json --saida resultados/"""

import argparse
import json
import os
import sys

from .pipeline import analisar


def main() -> int:
    ap = argparse.ArgumentParser(prog="agrostat", description="Análise de experimentos agronômicos.")
    ap.add_argument("--config", required=True, help="JSON com delineamento, colunas e opções")
    ap.add_argument("--saida", required=True, help="Pasta de saída (relatorio.md, resultados.json, figuras/)")
    a = ap.parse_args()
    with open(a.config, encoding="utf-8") as fh:
        cfg = json.load(fh)
    out = analisar(cfg, a.saida, base=os.path.dirname(os.path.abspath(a.config)))
    print(json.dumps({"relatorio": os.path.join(a.saida, "relatorio.md"), "frases": out.get("frases", [])},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
