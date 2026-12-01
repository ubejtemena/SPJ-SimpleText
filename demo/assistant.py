from __future__ import annotations

import json
import re
import threading
import unicodedata
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

USER_AGENT = "jednoducho-demo/1.0 (student project)"

ANALYSIS_SCHEMA = {
    "type": "object",
    "properties": {
        "terminy": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"termin": {"type": "string"}, "hladat": {"type": "string"}, "anglicky": {"type": "string"}},
                "required": ["termin", "hladat", "anglicky"],
            },
        },
        "priznaky": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"priznak": {"type": "string"}, "citat": {"type": "string"}, "dovod": {"type": "string"}},
                "required": ["priznak", "citat", "dovod"],
            },
        },
        "statistika": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"povodne": {"type": "string"}, "vysvetlenie": {"type": "string"}},
                "required": ["povodne", "vysvetlenie"],
            },
        },
        "otazky": {"type": "array", "items": {"type": "string"}},
        "pre_mna": {
            "type": "object",
            "properties": {"co_znamena": {"type": "string"}, "komu_dolezite": {"type": "string"}, "obavy": {"type": "string"}},
            "required": ["co_znamena", "komu_dolezite", "obavy"],
        },
    },
    "required": ["terminy", "priznaky", "statistika", "otazky", "pre_mna"],
}

EXPLAIN_SCHEMA = {
    "type": "object",
    "properties": {
        "vysvetlenia": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"termin": {"type": "string"}, "vysvetlenie": {"type": "string"}, "relevantne": {"type": "boolean"}},
                "required": ["termin", "vysvetlenie", "relevantne"],
            },
        }
    },
    "required": ["vysvetlenia"],
}

SYSTEM_ANALYSIS = """Si asistent, ktorý pomáha pacientovi porozumieť anglickému medicínskemu textu. Odpovedaj po slovensky a vráť iba JSON.

- "terminy": odborné medicínske a štatistické výrazy, ktorým laik nemusí rozumieť (najviac 8). Pole "termin" napíš presne tak, ako je v texte, pole "hladat" je slovenský názov pojmu vhodný na vyhľadanie v slovenskej Wikipédii a pole "anglicky" je úplný anglický názov pojmu bez skratiek (napr. pre „RR“ je to „relative risk“).
- "priznaky": iba príznaky, ktoré človek pociťuje alebo pozoruje na sebe (napr. bolesť, krvácanie, dýchavičnosť, strata vedomia) a pri ktorých má ihneď vyhľadať lekára alebo záchrannú službu. Lieky, liečba, vyšetrenia, štúdie ani názvy chorôb nie sú príznaky. Pole "priznak" je názov príznaku preložený do slovenčiny, pole "citat" je presná citácia z textu, kde sa príznak spomína, pole "dovod" jedna krátka veta, kedy treba s týmto príznakom ihneď vyhľadať lekára (napr. „Ak krvácanie neprestáva alebo je silné, volajte lekára.“). Ak v texte také príznaky nie sú, vráť prázdny zoznam.
- "statistika": najviac 5 najdôležitejších štatistických údajov o výsledkoch (percentá, relatívne riziko, pomer šancí, interval spoľahlivosti, p-hodnota, medián, počet účastníkov). Pole "povodne" je presná citácia z textu, pole "vysvetlenie" jedna veta pre laika, čo údaj znamená. Počítaj presne. Ak v texte také údaje nie sú, vráť prázdny zoznam.
- "otazky": 3 až 5 otázok, ktoré si pacient môže pripraviť pre lekára podľa obsahu textu.
- "pre_mna": čo text znamená pre bežného čitateľa. Pole "co_znamena" sú 1 až 2 vety, čo z textu vyplýva v praxi. Pole "komu_dolezite" je jedna veta, pre koho je informácia dôležitá. Pole "obavy" je pokojné a vecné posúdenie, či je podľa textu dôvod na obavy – nestraš ani falošne neupokojuj, nedávaj diagnózu ani rady o liečbe, a ak to z textu nevyplýva, napíš, že to treba prebrať s lekárom.

Nepridávaj informácie, ktoré nevyplývajú z textu."""

SYSTEM_EXPLAIN = """Vysvetľuješ odborné výrazy pacientovi po slovensky. Pre každý výraz dostaneš úryvok z Wikipédie.
Vysvetli výraz jednou až dvoma krátkymi vetami bežnými slovami. Použi iba informácie z úryvku.
Ak úryvok o danom výraze nehovorí, nastav "relevantne" na false a "vysvetlenie" nechaj prázdne. Vráť iba JSON."""

AUDIENCES = {
    "dieta": "Vysvetli tento medicínsky text po slovensky päťročnému dieťaťu. Použi veľmi krátke vety, bežné slová, žiadne čísla ani odborné výrazy, môžeš použiť jednoduché prirovnanie. Najviac 5 viet.",
    "dospely": "Prepíš tento medicínsky text po slovensky pre dospelého človeka bez medicínskeho vzdelania. Odborné výrazy nahraď bežnými slovami alebo ich vysvetli v zátvorke, čísla píš číslicami a povedz, čo znamenajú.",
    "student": "Zhrň tento medicínsky text po slovensky pre študenta medicíny. Zachovaj odborné výrazy a všetky čísla, píš stručne a presne.",
}

COMMON_RULE = " Nepridávaj informácie, ktoré v texte nie sú. Vráť iba výsledný text bez úvodu."


class Assistant:
    def __init__(self, ollama_url: str, model: str):
        self.ollama_url = ollama_url.rstrip("/")
        self.model = model
        self.cache: dict[tuple[str, str], dict | None] = {}
        self.lock = threading.Lock()

    def chat(self, system: str, user: str, schema: dict | None = None) -> str:
        body = {"model": self.model, "stream": False, "options": {"temperature": 0},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if schema:
            body["format"] = schema
        request = urllib.request.Request(self.ollama_url + "/api/chat", data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=300) as response:
            return json.loads(response.read())["message"]["content"].strip()

    def wikipedia(self, query: str, language: str) -> dict | None:
        key = (language, query.lower())
        with self.lock:
            if key in self.cache:
                return self.cache[key]
        url = f"https://{language}.wikipedia.org/w/api.php?" + urllib.parse.urlencode({
            "action": "query", "generator": "search", "gsrsearch": query, "gsrlimit": 3, "prop": "extracts|info|pageprops",
            "exintro": 1, "explaintext": 1, "exsentences": 3, "exlimit": 3, "inprop": "url", "redirects": 1, "format": "json", "utf8": 1})
        result = None
        try:
            pages = sorted(get_json(url).get("query", {}).get("pages", {}).values(), key=lambda page: page.get("index", 99))
        except (OSError, ValueError):
            pages = []
        for page in pages:
            if page.get("extract") and "disambiguation" not in page.get("pageprops", {}) and same_topic(query, page["title"]):
                result = {"nazov": page["title"], "url": page["fullurl"], "uryvok": page["extract"], "jazyk": language}
                break
        with self.lock:
            self.cache[key] = result
        return result

    def source_for(self, term: dict) -> dict | None:
        return self.wikipedia(term["hladat"], "sk") or self.wikipedia(term["anglicky"] or term["termin"], "en")

    def analyze(self, text: str) -> dict:
        analysis = json.loads(self.chat(SYSTEM_ANALYSIS, text, ANALYSIS_SCHEMA))
        terms = [t for t in analysis["terminy"] if t["termin"].strip() and t["termin"].lower() in text.lower()][:8]
        with ThreadPoolExecutor(max_workers=2) as pool:
            sources = list(pool.map(self.source_for, terms))
        found = [(t, s) for t, s in zip(terms, sources) if s]
        explanations = {}
        if found:
            prompt = "\n\n".join(f'Výraz: {t["termin"]}\nÚryvok z Wikipédie ({s["nazov"]}): {s["uryvok"]}' for t, s in found)
            for item in json.loads(self.chat(SYSTEM_EXPLAIN, prompt, EXPLAIN_SCHEMA))["vysvetlenia"]:
                explanations[item["termin"].lower()] = item
        result_terms = []
        for term, source in zip(terms, sources):
            item = explanations.get(term["termin"].lower())
            relevant = bool(source and item and item["relevantne"] and item["vysvetlenie"].strip())
            result_terms.append({
                "termin": term["termin"],
                "vysvetlenie": item["vysvetlenie"].strip() if relevant else "",
                "zdroj": {"nazov": source["nazov"], "url": source["url"], "jazyk": source["jazyk"]} if relevant else None,
            })
        flags = [f for f in analysis["priznaky"] if f["citat"].strip() and f["citat"].strip().lower() in text.lower()]
        return {"model": self.model, "terminy": result_terms, "priznaky": [{"priznak": f["priznak"], "dovod": f["dovod"]} for f in flags],
                "statistika": analysis["statistika"], "otazky": analysis["otazky"][:5], "pre_mna": analysis["pre_mna"]}

    def audience(self, text: str, audience: str) -> dict:
        return {"model": self.model, "text": self.chat(AUDIENCES[audience] + COMMON_RULE, text)}


def stems(text: str) -> set[str]:
    plain = unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()
    return {word[:5] for word in re.findall(r"[a-z0-9]+", plain) if len(word) >= 3}


def same_topic(query: str, title: str) -> bool:
    wanted = stems(query)
    return bool(wanted) and wanted <= stems(title)


def get_json(url: str, attempts: int = 3) -> dict:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "identity"})
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=15) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as error:
            if error.code != 429 or attempt == attempts - 1:
                raise
            time.sleep(float(error.headers.get("Retry-After") or 2) + attempt)
    return {}
