"""Valid.Ia - API sem modelo de IA.
Busca o texto selecionado em fontes acadêmicas e de checagem e devolve as
evidências encontradas. NÃO decide se o texto é verdadeiro: mede quanto o
texto aparece sustentado em fontes e mostra os links para o usuário conferir.
"""
import asyncio
import os
import re
import unicodedata

import httpx
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="Valid.Ia")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

TIMEOUT = 8.0
UA = {"User-Agent": "ValidIa/0.1 (mailto:%s)" % os.getenv("CONTACT_EMAIL", "contato@example.com")}

STOP = set("""a o as os um uma uns umas de do da dos das em no na nos nas por para com sem sob sobre entre
e ou mas que se como mais menos muito muita foi era ser são sao está esta estão estao tem têm ter há ha
ao aos à às pelo pela pelos pelas seu sua seus suas este esta estes estas esse essa isso isto aquele aquela
the of and or in on at to is are was were be been for with by from that this these those it its as an""".split())


class Entrada(BaseModel):
    text: str
    url: str | None = None
    timestamp: int | None = None


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFD", s.lower())
    return "".join(c for c in s if unicodedata.category(c) != "Mn")


def termos_chave(texto: str, n: int = 8) -> list[str]:
    vistos, saida = set(), []
    for p in re.findall(r"[\wÀ-ÿ]+", texto):
        k = _norm(p)
        if (len(k) > 3 or k.isdigit()) and k not in STOP and k not in vistos:
            vistos.add(k)
            saida.append(k)
    # prioriza termos longos e números (mais específicos)
    saida.sort(key=lambda t: (not t.isdigit(), -len(t)))
    return saida[:n]


def sobreposicao(termos: list[str], *campos: str | None) -> float:
    if not termos:
        return 0.0
    base = _norm(" ".join(c for c in campos if c))
    achou = sum(1 for t in termos if t[:5] in base)
    return round(achou / len(termos), 2)


def _client() -> httpx.AsyncClient:  # separado para facilitar testes
    return httpx.AsyncClient(timeout=TIMEOUT, headers=UA)


def _item(fonte, titulo, ano, link, trecho):
    return {"fonte": fonte, "titulo": (titulo or "").strip(), "ano": ano, "link": link,
            "trecho": (trecho or "").strip()[:300]}


async def scholar(c, q):
    key = os.getenv("SERPAPI_KEY")
    if not key:
        raise RuntimeError("SERPAPI_KEY não configurada")
    r = await c.get("https://serpapi.com/search.json",
                    params={"engine": "google_scholar", "q": q, "hl": "pt", "num": 5, "api_key": key})
    r.raise_for_status()
    out = []
    for x in r.json().get("organic_results", [])[:5]:
        resumo = (x.get("publication_info") or {}).get("summary", "")
        m = re.search(r"\b(19|20)\d{2}\b", resumo)
        out.append(_item("Google Acadêmico", x.get("title"), int(m.group()) if m else None,
                         x.get("link"), x.get("snippet")))
    return out


def _abstract_openalex(inv):
    if not inv:
        return ""
    pos = {}
    for palavra, idxs in inv.items():
        for i in idxs:
            pos[i] = palavra
    return " ".join(pos[i] for i in sorted(pos))


async def openalex(c, q):
    key = os.getenv("OPENALEX_API_KEY")
    params = {"search": q, "per-page": 5}
    if key:
        params["api_key"] = key
    if os.getenv("CONTACT_EMAIL"):
        params["mailto"] = os.getenv("CONTACT_EMAIL")
    r = await c.get("https://api.openalex.org/works", params=params)
    r.raise_for_status()
    return [_item("OpenAlex", w.get("title"), w.get("publication_year"),
                  w.get("doi") or w.get("id"), _abstract_openalex(w.get("abstract_inverted_index")))
            for w in r.json().get("results", [])]


async def semantic(c, q):
    h = {"x-api-key": os.environ["S2_API_KEY"]} if os.getenv("S2_API_KEY") else {}
    r = await c.get("https://api.semanticscholar.org/graph/v1/paper/search",
                    params={"query": q, "limit": 5, "fields": "title,year,abstract,url"}, headers=h)
    r.raise_for_status()
    return [_item("Semantic Scholar", p.get("title"), p.get("year"), p.get("url"), p.get("abstract"))
            for p in r.json().get("data", [])]


async def europepmc(c, q):
    r = await c.get("https://www.ebi.ac.uk/europepmc/webservices/rest/search",
                    params={"query": q, "format": "json", "pageSize": 5, "resultType": "core"})
    r.raise_for_status()
    out = []
    for p in r.json().get("resultList", {}).get("result", []):
        link = ("https://doi.org/" + p["doi"]) if p.get("doi") else \
            f"https://europepmc.org/article/{p.get('source')}/{p.get('id')}"
        ano = int(p["pubYear"]) if str(p.get("pubYear", "")).isdigit() else None
        out.append(_item("Europe PMC", p.get("title"), ano, link, p.get("abstractText")))
    return out


def _classe_rotulo(rotulo: str) -> str:
    r = _norm(rotulo or "")
    if any(k in r for k in ("falso", "fake", "enganoso", "engano", "nao e verdade", "incorreto", "false", "mentira")):
        return "falso"
    if any(k in r for k in ("verdadeiro", "verdade", "correto", "true", "fato")):
        return "verdadeiro"
    if any(k in r for k in ("parcial", "misto", "mixed", "exagerado", "distorcido", "descontextualizado")):
        return "misto"
    return "indefinido"


async def factcheck(c, q, termos):
    key = os.getenv("FACTCHECK_API_KEY")
    if not key:
        raise RuntimeError("FACTCHECK_API_KEY não configurada")
    r = await c.get("https://factchecktools.googleapis.com/v1alpha1/claims:search",
                    params={"query": q, "languageCode": "pt", "pageSize": 5, "key": key})
    r.raise_for_status()
    out = []
    for cl in r.json().get("claims", []):
        for rev in cl.get("claimReview", []):
            sim = sobreposicao(termos, cl.get("text"))
            out.append({"afirmacao_checada": cl.get("text"),
                        "publicador": (rev.get("publisher") or {}).get("name"),
                        "rotulo": rev.get("textualRating"),
                        "classe": _classe_rotulo(rev.get("textualRating")),
                        "link": rev.get("url"), "similaridade": sim})
    return [x for x in out if x["similaridade"] >= 0.6]


def checar_token(auth: str | None):
    t = os.getenv("API_TOKEN")
    if t and auth != f"Bearer {t}":
        raise HTTPException(401, "Token inválido")


@app.get("/api")
async def status():
    return {"status": "ok", "sem_modelo_ia": True,
            "scholar_key": bool(os.getenv("SERPAPI_KEY")),
            "factcheck_key": bool(os.getenv("FACTCHECK_API_KEY")),
            "openalex_key": bool(os.getenv("OPENALEX_API_KEY"))}


@app.post("/api/validar")
async def validar(e: Entrada, authorization: str | None = Header(None)):
    checar_token(authorization)
    texto = e.text.strip()
    if len(texto) < 15:
        raise HTTPException(422, "Selecione um trecho maior (mínimo 15 caracteres).")
    termos = termos_chave(texto)
    q = " ".join(termos) if termos else texto[:200]

    async with _client() as c:
        mods = {"google_academico": scholar(c, q), "openalex": openalex(c, q),
                "semantic_scholar": semantic(c, q), "europe_pmc": europepmc(c, q)}
        mods_fc = factcheck(c, texto[:300], termos)
        res = await asyncio.gather(*mods.values(), mods_fc, return_exceptions=True)

    nomes = list(mods) + ["google_fact_check"]
    avisos, fontes, checagens, modulos = [], [], [], {}
    for nome, r in zip(nomes, res):
        if isinstance(r, Exception):
            if isinstance(r, httpx.HTTPStatusError):
                msg = f"HTTP {r.response.status_code}"  # sem URL: ela contém chaves
            elif isinstance(r, httpx.TimeoutException):
                msg = "tempo esgotado"
            elif isinstance(r, RuntimeError):
                msg = str(r)
            else:
                msg = r.__class__.__name__
            avisos.append(f"{nome}: {msg}")
            modulos[nome] = {"ok": False, "erro": msg}
        elif nome == "google_fact_check":
            checagens = r
            modulos[nome] = {"ok": True, "encontrados": len(r)}
        else:
            for it in r:
                it["similaridade"] = sobreposicao(termos, it["titulo"], it["trecho"])
            fontes += r
            modulos[nome] = {"ok": True, "encontrados": len(r)}

    fontes = [f for f in fontes if f["similaridade"] >= 0.4]
    fontes.sort(key=lambda f: f["similaridade"], reverse=True)
    fortes = [f for f in fontes if f["similaridade"] >= 0.6]
    bases_fortes = {f["fonte"] for f in fortes}

    if checagens:
        classes = [c["classe"] for c in checagens if c["classe"] != "indefinido"]
        pubs = {c["publicador"] for c in checagens}
        if classes and len(set(classes)) == 1:
            veredito = f"checado como {classes[0]} por {', '.join(sorted(p for p in pubs if p))}"
        else:
            veredito = "há checagens sobre o tema, com resultados diferentes ou sem classificação"
        confianca = "alta" if len(pubs) >= 2 and len(set(classes)) == 1 else "média"
    elif len(bases_fortes) >= 2:
        veredito, confianca = "tema encontrado em várias fontes acadêmicas", "média"
    elif fortes:
        veredito, confianca = "tema encontrado em uma fonte acadêmica", "baixa"
    else:
        veredito, confianca = "nenhuma fonte encontrada", "baixa"

    return {"modo": "real", "veredito": veredito, "confianca": confianca,
            "aviso": "Este resultado mostra onde o tema aparece em fontes. Não prova que o texto é verdadeiro: confira os links.",
            "checagens": checagens, "fontes": fontes[:5], "termos_busca": termos,
            "modulos": modulos, "avisos": avisos}


# --- Compatibilidade com o roteamento do Vercel ---------------------------
# Dependendo de como o Vercel entrega a requisição, o caminho original pode
# chegar diferente (ex.: "/" ou "/api/index"). Aqui normalizamos pelo método.
@app.middleware("http")
async def normalizar_caminho(request, call_next):
    p = request.scope.get("path", "/").rstrip("/") or "/"
    if p not in ("/api", "/api/validar", "/docs", "/openapi.json"):
        destino = "/api/validar" if request.method == "POST" else "/api"
        request.scope["path"] = destino
        request.scope["raw_path"] = destino.encode()
    return await call_next(request)
