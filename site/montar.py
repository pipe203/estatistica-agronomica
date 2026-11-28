"""Embute as figuras no HTML (data URI) para gerar um único arquivo autocontido.

Uso: python3 ~/agrostat/site/montar.py pagina.html saida/index.html
Cada <img src="caminho.png|jpg|svg"> relativo ao HTML de entrada vira data URI. Imagens ausentes interrompem com erro.
"""

import base64
import mimetypes
import os
import re
import sys


def montar(entrada: str, saida: str) -> None:
    base = os.path.dirname(os.path.abspath(entrada))
    html = open(entrada, encoding="utf-8").read()

    def troca(m):
        src = m.group(2)
        if src.startswith(("data:", "http:", "https:")):
            return m.group(0)
        caminho = os.path.join(base, src)
        if not os.path.exists(caminho):
            raise FileNotFoundError(f"figura não encontrada: {src}")
        tipo = mimetypes.guess_type(caminho)[0] or "application/octet-stream"
        dados = base64.b64encode(open(caminho, "rb").read()).decode()
        return f'{m.group(1)}data:{tipo};base64,{dados}{m.group(3)}'

    html = re.sub(r'(<img\b[^>]*\bsrc=")([^"]+)(")', troca, html)
    os.makedirs(os.path.dirname(os.path.abspath(saida)), exist_ok=True)
    open(saida, "w", encoding="utf-8").write(html)
    print(f"{saida}: {os.path.getsize(saida) / 1e6:.1f} MB")


if __name__ == "__main__":
    montar(sys.argv[1], sys.argv[2])
