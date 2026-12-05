import { useEffect, useRef, useState } from "react";
import { analyze, fetchModels, fetchResults, simplify, type MetricsRow, type Mode, type ModelInfo, type SimplifyResult } from "./api";
import { AudienceVersions } from "./Audience";
import { EXAMPLES } from "./examples";
import { Logo } from "./Logo";
import { wordsLabel } from "./findings";
import { CopyButton, OutputBody, SourceBody } from "./Panels";
import { PatientNotes, type AnalysisState } from "./PatientNotes";
import { Summary } from "./Summary";
import { formatNumber, readability } from "./textStats";
import { toDigits } from "./numbers";

const REPO_URL = "https://github.com/ubejtemena/SPJ-SimpleText";

type Page = "zjednodusenie" | "porovnanie" | "vysledky" | "o-projekte";

const PAGES: { id: Page; label: string }[] = [
  { id: "zjednodusenie", label: "Zjednodušenie" },
  { id: "porovnanie", label: "Porovnanie" },
  { id: "vysledky", label: "Výsledky" },
  { id: "o-projekte", label: "O projekte" },
];

interface Run {
  source: string;
  results: SimplifyResult[];
}

function currentPage(): Page {
  const hash = window.location.hash.replace("#", "");
  return PAGES.some((page) => page.id === hash) ? (hash as Page) : "zjednodusenie";
}

function countWords(text: string) {
  return text.trim() ? text.trim().split(/\s+/).length : 0;
}

export default function App() {
  const [page, setPage] = useState<Page>(currentPage);
  const [models, setModels] = useState<ModelInfo[] | null>(null);
  const [modelsFailed, setModelsFailed] = useState(false);
  const [selected, setSelected] = useState("");
  const [text, setText] = useState("");
  const [mode, setMode] = useState<Mode>("sentences");
  const [exampleIndex, setExampleIndex] = useState(0);
  const [dyslexia, setDyslexia] = useState(() => {
    try {
      return localStorage.getItem("dyslexia") === "1";
    } catch {
      return false;
    }
  });

  useEffect(() => {
    document.documentElement.classList.toggle("dyslexia", dyslexia);
    try {
      localStorage.setItem("dyslexia", dyslexia ? "1" : "0");
    } catch {
      return;
    }
  }, [dyslexia]);

  useEffect(() => {
    const onHash = () => setPage(currentPage());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  useEffect(() => {
    fetchModels()
      .then((list) => {
        setModels(list);
        if (list[0]) chooseModel(list[0]);
      })
      .catch(() => setModelsFailed(true));
  }, []);

  function chooseModel(model: ModelInfo) {
    setSelected(model.id);
    setMode(model.task === "document" ? "whole" : "sentences");
  }

  function levelModels(level: Mode) {
    const matching = (models ?? []).filter((model) => model.task === (level === "whole" ? "document" : "sentence"));
    return matching.length ? matching : models ?? [];
  }

  function changeMode(level: Mode) {
    setMode(level);
    const options = levelModels(level);
    if (options[0] && !options.some((model) => model.id === selected)) setSelected(options[0].id);
  }

  function loadExample() {
    setText(EXAMPLES[exampleIndex % EXAMPLES.length]);
    setExampleIndex((value) => value + 1);
  }

  const shared = { models, modelsFailed, text, setText, mode, setMode: changeMode, loadExample };

  return (
    <div className="flex min-h-dvh flex-col">
      <header className="border-b border-line bg-page">
        <div className="mx-auto flex max-w-[1240px] flex-wrap items-stretch gap-x-8 px-5 sm:px-10">
          <a href="#zjednodusenie" className="flex items-center py-3" aria-label="jednoducho">
            <Logo />
          </a>
          <span className="my-4 hidden w-px bg-line sm:block" aria-hidden />
          <nav className="flex flex-wrap items-stretch gap-x-2 text-lg">
            {PAGES.map((item) => (
              <a
                key={item.id}
                href={`#${item.id}`}
                aria-current={page === item.id ? "page" : undefined}
                className={`flex items-center border-b-[3px] px-3 py-3 ${
                  page === item.id ? "border-green font-bold text-green" : "border-transparent text-muted hover:text-ink"
                }`}
              >
                {item.label}
              </a>
            ))}
          </nav>
          <button
            type="button"
            aria-pressed={dyslexia}
            onClick={() => setDyslexia((value) => !value)}
            className={`my-3 ml-auto self-center rounded border px-4 py-2 text-base font-semibold ${
              dyslexia ? "border-green bg-green text-white hover:bg-green-hover" : "border-line bg-surface hover:bg-page"
            }`}
          >
            Režim pre dyslexiu
          </button>
        </div>
      </header>

      <main className="mx-auto w-full max-w-[1240px] flex-1 px-5 py-9 sm:px-10">
        {page === "zjednodusenie" && <SimplifyPage {...shared} options={models && levelModels(mode)} selected={selected} onSelect={(id) => models && chooseModel(models.find((model) => model.id === id) ?? models[0])} />}
        {page === "porovnanie" && <ComparePage {...shared} />}
        {page === "vysledky" && <ResultsPage />}
        {page === "o-projekte" && <AboutPage />}
      </main>

      <footer className="mx-auto w-full max-w-[1240px] px-5 pb-8 sm:px-10">
        <p className="border-t border-line pt-5 text-[15px] text-muted">
          Výstup modelu môže obsahovať chyby a nenahrádza radu lekára. Zachovanie významu overte v pôvodnom texte.
        </p>
      </footer>
    </div>
  );
}

interface SharedProps {
  models: ModelInfo[] | null;
  modelsFailed: boolean;
  text: string;
  setText: (value: string) => void;
  mode: Mode;
  setMode: (mode: Mode) => void;
  loadExample: () => void;
}

function useSimplify() {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [run, setRun] = useState<Run | null>(null);
  async function go(source: string, mode: Mode, ids: string[]) {
    if (!source.trim() || !ids.length) return;
    setBusy(true);
    setError("");
    try {
      setRun({ source: source.trim(), results: await simplify(source.trim(), mode, ids) });
    } catch (caught) {
      setError(caught instanceof TypeError ? "Server modelu nie je dostupný. Spustite demo/server.py." : (caught as Error).message);
    } finally {
      setBusy(false);
    }
  }
  return { busy, error, run, go };
}

function Toolbar({
  mode,
  setMode,
  children,
  loadExample,
  action,
}: {
  mode: Mode;
  setMode: (mode: Mode) => void;
  children?: React.ReactNode;
  loadExample: () => void;
  action: React.ReactNode;
}) {
  return (
    <div className="mt-7 flex flex-wrap items-center gap-x-6 gap-y-4 text-lg">
      <div className="flex items-center gap-4">
        <span className="font-bold">Úroveň:</span>
        <div role="radiogroup" aria-label="Úroveň" className="flex overflow-hidden rounded border border-line bg-surface">
          {(
            [
              ["whole", "Dokument"],
              ["sentences", "Veta"],
            ] as const
          ).map(([value, label]) => (
            <button
              key={value}
              type="button"
              role="radio"
              aria-checked={mode === value}
              onClick={() => setMode(value)}
              className={`px-6 py-2 ${mode === value ? "bg-green text-white" : "hover:bg-page"}`}
            >
              {label}
            </button>
          ))}
        </div>
      </div>
      {children}
      <span className="hidden h-7 w-px bg-line md:block" aria-hidden />
      <button type="button" onClick={loadExample} className="font-semibold text-green underline underline-offset-4 hover:text-green-hover">
        Načítať príklad
      </button>
      <div className="ml-auto">{action}</div>
    </div>
  );
}

function PrimaryButton({ busy, disabled, onClick, label }: { busy: boolean; disabled: boolean; onClick: () => void; label: string }) {
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={disabled || busy}
      className="rounded bg-green px-8 py-3 text-lg font-semibold text-white hover:bg-green-hover disabled:cursor-not-allowed disabled:opacity-50"
    >
      {busy ? "Pracujem…" : label}
    </button>
  );
}

function PanelHeader({
  title,
  words,
  copyText,
  copyLabel,
  onEdit,
}: {
  title: string;
  words: number;
  copyText: string;
  copyLabel: string;
  onEdit?: () => void;
}) {
  return (
    <div className="flex items-center justify-between gap-4 border-b border-line px-5 py-4">
      <h2 className="label">{title}</h2>
      <span className="flex items-center gap-4 text-[17px] text-muted">
        {onEdit && (
          <button type="button" onClick={onEdit} className="font-semibold text-green underline underline-offset-4 hover:text-green-hover">
            Upraviť
          </button>
        )}
        {wordsLabel(words)}
        <CopyButton text={copyText} label={copyLabel} />
      </span>
    </div>
  );
}

function SimplifyPage({ models, modelsFailed, text, setText, mode, setMode, loadExample, options, selected, onSelect }: SharedProps & { options: ModelInfo[] | null; selected: string; onSelect: (id: string) => void }) {
  const { busy, error, run, go } = useSimplify();
  const [editing, setEditing] = useState(true);
  const inputRef = useRef<HTMLTextAreaElement>(null);
  const result = run?.results[0];
  const rendered = Boolean(run && result && !editing && !busy && run.source === text.trim());
  const [analysis, setAnalysis] = useState<AnalysisState | null>(null);
  const terms = analysis?.status === "done" ? analysis.data.terminy : null;
  const flags = analysis?.status === "done" && !busy ? analysis.data.priznaky : [];

  useEffect(() => {
    if (!run) return;
    let active = true;
    setAnalysis({ status: "loading" });
    analyze(run.source)
      .then((data) => active && setAnalysis({ status: "done", data }))
      .catch((caught: Error) => active && setAnalysis({ status: "error", message: caught instanceof TypeError ? "server nie je dostupný." : caught.message }));
    return () => {
      active = false;
    };
  }, [run]);

  async function submit() {
    await go(text, mode, [selected]);
    setEditing(false);
  }

  function edit() {
    setEditing(true);
    setTimeout(() => inputRef.current?.focus(), 0);
  }

  return (
    <>
      <h1 className="text-[34px] font-bold tracking-tight">Zjednodušenie textu</h1>
      <p className="mt-2 max-w-3xl text-lg text-muted">
        Vložte text, ktorý vám dal lekár, alebo text o liečbe, ktorý ste našli. Prepíšeme ho jednoduchšie, vysvetlíme odborné výrazy a pripravíme otázky
        pre lekára. Model zatiaľ pracuje s anglickým textom.
      </p>
      <Toolbar
        mode={mode}
        setMode={setMode}
        loadExample={() => {
          loadExample();
          setEditing(true);
        }}
        action={<PrimaryButton busy={busy} disabled={!text.trim() || !models?.length} onClick={submit} label="Zjednodušiť" />}
      >
        <span className="hidden h-7 w-px bg-line md:block" aria-hidden />
        <label className="flex items-center gap-4">
          <span className="font-bold">Model:</span>
          <ModelSelect models={options} failed={modelsFailed} value={selected} onChange={onSelect} />
        </label>
      </Toolbar>

      {flags.length > 0 && (
        <div role="note" className="mt-8 border-l-4 border-alert bg-alert-soft px-5 py-4 text-[17px] leading-snug">
          <p className="font-bold text-alert">Kedy ísť k lekárovi</p>
          <p className="mt-1">Text spomína príznaky alebo stavy, pri ktorých treba vyhľadať pomoc:</p>
          <ul className="mt-1 list-disc space-y-1 pl-6">
            {flags.map((flag) => (
              <li key={flag.priznak}>
                <strong>{flag.priznak}</strong> – {flag.dovod}
              </li>
            ))}
          </ul>
          <p className="mt-2">
            Ak máte niektorý z týchto príznakov práve teraz, nečakajte a volajte záchrannú službu <strong>155</strong> alebo <strong>112</strong>.
          </p>
        </div>
      )}

      <div className="mt-8 grid border border-line bg-surface md:grid-cols-2">
        <section className="flex min-h-[360px] flex-col border-line md:border-r">
          <PanelHeader
            title="Pôvodný text"
            words={countWords(text)}
            copyText={text}
            copyLabel="Kopírovať pôvodný text"
            onEdit={rendered ? edit : undefined}
          />
          {rendered && result ? (
            <div className="flex-1 px-6 py-5 reading text-[19px] leading-[1.6]">
              <SourceBody source={run!.source} result={result} terms={terms ?? []} />
            </div>
          ) : (
            <textarea
              ref={inputRef}
              aria-label="Pôvodný text"
              value={text}
              onChange={(event) => setText(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
                  event.preventDefault();
                  submit();
                }
              }}
              placeholder="Vložte anglický text od lekára alebo o liečbe, napríklad zo správy, letáka alebo zo štúdie."
              className="flex-1 resize-none bg-transparent px-6 py-5 reading text-[19px] leading-[1.6] outline-none placeholder:text-muted/70"
            />
          )}
        </section>
        <section aria-live="polite" aria-busy={busy} className="flex min-h-[360px] flex-col border-t border-line md:border-t-0">
          <PanelHeader title="Zjednodušený text" words={countWords(result?.simplified ?? "")} copyText={toDigits(result?.simplified ?? "")} copyLabel="Kopírovať zjednodušený text" />
          <div className="flex-1 px-6 py-5 reading text-[19px] leading-[1.6]">
            {busy ? (
              <p className="text-muted">Model pracuje…</p>
            ) : error ? (
              <p role="alert" className="text-alert">
                {error}
              </p>
            ) : run && result ? (
              <OutputBody source={run.source} result={result} />
            ) : (
              <p className="text-muted/80">Tu sa zobrazí zjednodušený text.</p>
            )}
          </div>
        </section>
      </div>

      <div className="mt-6 flex flex-wrap items-center gap-x-4 gap-y-2 text-[17px]">
        <span className="flex items-center gap-2">
          <span className="h-4 w-6 rounded-sm bg-term" aria-hidden /> Odborný výraz (vysvetlenie z Wikipédie po kliknutí)
        </span>
        <span aria-hidden>·</span>
        <span className="flex items-center gap-2">
          <span className="h-4 w-6 rounded-sm bg-removed-mark" aria-hidden /> Vynechaný obsah
        </span>
        <span aria-hidden>·</span>
        <span className="flex items-center gap-2">
          <span className="new-number text-transparent select-none" aria-hidden>
            0000
          </span>
          Číslo navyše (chyba)
        </span>
        {result && !busy && (
          <span className="ml-auto text-[15px] text-muted">
            {result.id}, {formatNumber(result.seconds, 1)} s
          </span>
        )}
      </div>

      {run && result && !busy && (
        <>
          <AudienceVersions key={run.source} source={run.source} />
          {analysis && <PatientNotes analysis={analysis} />}
          <Summary source={run.source} result={result} terms={terms} />
        </>
      )}
    </>
  );
}

function ComparePage({ models, modelsFailed, text, setText, mode, setMode, loadExample }: SharedProps) {
  const { busy, error, run, go } = useSimplify();
  const task = mode === "whole" ? "document" : "sentence";
  const matching = (models ?? []).filter((model) => model.task === task);
  const compared = matching.length ? matching : models ?? [];
  return (
    <>
      <h1 className="text-[34px] font-bold tracking-tight">Porovnanie modelov</h1>
      <p className="mt-2 max-w-3xl text-lg text-muted">
        Ten istý text zjednodušia naraz všetky modely trénované na zvolenej úrovni, aby sa dali porovnať vedľa seba. Vetné modely prepisujú text po vetách,
        dokumentové celý text naraz.
      </p>
      <Toolbar
        mode={mode}
        setMode={setMode}
        loadExample={loadExample}
        action={
          <PrimaryButton
            busy={busy}
            disabled={!text.trim() || !compared.length}
            onClick={() => go(text, mode, compared.map((model) => model.id))}
            label="Porovnať"
          />
        }
      >
        {modelsFailed ? (
          <span className="text-alert">Server modelu nebeží.</span>
        ) : (
          models && <span className="text-muted">{compared.map((model) => model.id).join(", ")}</span>
        )}
      </Toolbar>
      <div className="mt-8 border border-line bg-surface">
        <PanelHeader title="Pôvodný text" words={countWords(text)} copyText={text} copyLabel="Kopírovať pôvodný text" />
        <textarea
          aria-label="Pôvodný text"
          value={text}
          onChange={(event) => setText(event.target.value)}
          placeholder="Vložte anglický odborný text."
          rows={4}
          className="block w-full resize-y bg-transparent px-6 py-5 reading text-[19px] leading-[1.6] outline-none placeholder:text-muted/70"
        />
      </div>
      {error && (
        <p role="alert" className="mt-6 text-alert">
          {error}
        </p>
      )}
      {run && !busy && (
        <div className="mt-8 grid gap-px border border-line bg-line" style={{ gridTemplateColumns: `repeat(auto-fit, minmax(280px, 1fr))` }}>
          {run.results.map((result) => {
            const before = readability(run.source);
            const after = readability(result.simplified);
            return (
              <section key={result.id} className="flex flex-col bg-surface">
                <div className="border-b border-line px-5 py-4">
                  <h2 className="label">{result.id}</h2>
                  <p className="mt-1 text-[15px] text-muted">
                    {result.kind === "decoder-only" ? "dekodér" : "kodér-dekodér"}, {formatNumber(result.seconds, 1)} s
                    {before !== null && after !== null && `, čitateľnosť ${formatNumber(before, 1)} na ${formatNumber(after, 1)}`}
                  </p>
                </div>
                <div className="flex-1 px-5 py-4 text-[18px] leading-[1.6]">
                  <OutputBody source={run.source} result={result} />
                </div>
              </section>
            );
          })}
        </div>
      )}
    </>
  );
}

function ResultsPage() {
  const [rows, setRows] = useState<MetricsRow[] | null>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    fetchResults().then(setRows).catch(() => setFailed(true));
  }, []);
  const best = (key: "sari" | "bleu" | "bertscore", row: MetricsRow) =>
    Math.max(...(rows ?? []).filter((other) => other.task === row.task && other.split === row.split && other[key] != null).map((other) => other[key] as number));
  return (
    <>
      <h1 className="text-[34px] font-bold tracking-tight">Výsledky na testovacích dátach</h1>
      <p className="mt-2 max-w-3xl text-lg text-muted">
        Každý model bol vyhodnotený na tých istých dátach rovnakým skriptom. Tabuľka sa načíta zo súborov s metrikami v repozitári, najlepšia hodnota je
        zvýraznená zvlášť pre každú úroveň a dáta.
      </p>
      {failed && <p className="mt-6 text-alert">Výsledky sa nepodarilo načítať zo servera.</p>}
      {rows && (
        <div className="mt-8 overflow-x-auto border border-line bg-surface">
          <table className="w-full border-collapse text-left text-[17px]">
            <thead>
              <tr className="border-b border-line">
                {["Model", "Úroveň", "Dáta", "Príklady", "SARI", "BLEU", "BERTScore"].map((title, index) => (
                  <th key={title} className={`label px-5 py-4 ${index >= 3 ? "text-right" : ""}`}>
                    {title}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => (
                <tr key={row.folder} className="border-b border-line last:border-b-0">
                  <td className="px-5 py-3 font-bold">{row.label}</td>
                  <td className="px-5 py-3">{row.task === "document" ? "Dokument" : "Veta"}</td>
                  <td className="px-5 py-3">{row.split === "test" ? "test" : "validácia"}</td>
                  <td className="px-5 py-3 text-right tabular-nums">{row.examples?.toLocaleString("sk-SK")}</td>
                  {(["sari", "bleu", "bertscore"] as const).map((key) => (
                    <td key={key} className={`px-5 py-3 text-right tabular-nums ${row[key] != null && row[key] === best(key, row) ? "font-bold text-green" : ""}`}>
                      {row[key] == null ? "–" : formatNumber(row[key] as number, 2)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <dl className="mt-8 grid max-w-4xl gap-5 text-[17px] sm:grid-cols-3">
        <div>
          <dt className="font-bold">SARI</dt>
          <dd className="mt-1 text-muted">Hodnotí úpravy pri zjednodušovaní: čo model pridal, ponechal a vynechal oproti originálu a referencii.</dd>
        </div>
        <div>
          <dt className="font-bold">BLEU</dt>
          <dd className="mt-1 text-muted">Zhoda n-gramov s referenčným textom. Nevidí, či je výsledok jednoduchší.</dd>
        </div>
        <div>
          <dt className="font-bold">BERTScore</dt>
          <dd className="mt-1 text-muted">
            Významová podobnosť s referenciou cez kontextové embeddingy modelu RoBERTa. Pri prázdnej referencii je skóre 0, preto je pri vetách nízke pre
            všetky modely.
          </dd>
        </div>
      </dl>
    </>
  );
}

function AboutPage() {
  return (
    <article className="max-w-3xl text-[19px] leading-[1.65]">
      <h1 className="text-[34px] font-bold tracking-tight">O projekte</h1>
      <p className="mt-6">
        Projekt rieši úlohu 1 súťaže CLEF SimpleText: automaticky prepísať odborný medicínsky text do jazyka, ktorému rozumie pacient. Pracujeme s korpusom
        Cochrane-auto, ktorý obsahuje abstrakty systematických prehľadov Cochrane a k nim súhrny pre laikov.
      </p>
      <p className="mt-4">
        Úlohu riešime na dvoch úrovniach: zjednodušenie jednotlivých viet (11 510 / 1 697 / 1 512 párov na trénovanie, validáciu a test) a zjednodušenie celých
        dokumentov (3 967 / 500 / 502 párov). Ako baseline sme doladili model BART-base a s rovnakými dátami a metrikami porovnávame ďalšie modely.
      </p>
      <p className="mt-4">
        Aplikácia je určená pacientom. Človek do nej vloží text od lekára alebo text o liečbe, ktorý našiel, a dostane jednoduchšiu verziu. Odborné výrazy
        vysvetlíme po slovensky a podľa obsahu textu navrhneme otázky, na ktoré sa oplatí opýtať lekára.
      </p>
      <p className="mt-4">
        Odborné výrazy, štatistické údaje, nebezpečné príznaky a otázky pre lekára nájde v texte jazykový model gemma3:4b, ktorý beží lokálne cez Ollama.
        Každý výraz vyhľadáme v slovenskej Wikipédii (ak tam nie je, v anglickej) a model ho vysvetlí iba podľa nájdeného úryvku – pri vysvetlení je
        odkaz na zdroj. Do Wikipédie posielame iba hľadaný výraz, nie váš text. Ten istý model pripraví aj vysvetlenie celého textu po slovensky pre dieťa,
        dospelého alebo študenta medicíny.
      </p>
      <p className="mt-4">
        Čísla napísané slovami prepíšeme na číslice a režim pre dyslexiu zväčší písmo, rozostupy a riadkovanie.
      </p>
      <p className="mt-4">
        Aplikácia zároveň ukazuje, čo model s textom urobil: zvýrazní vynechaný obsah a čísla, ktoré v pôvodnom texte nie sú, a porovná čitateľnosť pred a po
        zjednodušení.
      </p>
      <p className="mt-4">
        Obmedzenia: model pracuje s anglickým textom a bol trénovaný na abstraktoch Cochrane, takže najlepšie zvláda texty o výsledkoch výskumu liečby. Výstup
        môže obsahovať chyby a nenahrádza radu lekára.
      </p>
      <h2 className="label mt-10">Tím</h2>
      <p className="mt-3">Kyrylo Tarasov, Nika Meskhi, Volodymyr Vulchyn, Fylyp Redkin</p>
      <p className="mt-6 text-[17px] text-muted">
        Spracovanie prirodzeného jazyka, FEI TUKE 2026/2027.{" "}
        <a href={REPO_URL} target="_blank" rel="noreferrer" className="font-semibold text-green underline underline-offset-4">
          Zdrojový kód na GitHube
        </a>
      </p>
    </article>
  );
}

function ModelSelect({ models, failed, value, onChange }: { models: ModelInfo[] | null; failed: boolean; value: string; onChange: (id: string) => void }) {
  if (failed) return <span className="text-alert">Server modelu nebeží</span>;
  return (
    <span className="relative">
      <select
        value={value}
        onChange={(event) => onChange(event.target.value)}
        disabled={!models}
        className="w-72 max-w-full appearance-none rounded border border-line bg-surface py-2 pr-10 pl-4 text-lg"
      >
        {!models && <option>Načítavam…</option>}
        {models?.map((model) => (
          <option key={model.id} value={model.id}>
            {model.id}
          </option>
        ))}
      </select>
      <svg viewBox="0 0 16 16" className="pointer-events-none absolute top-1/2 right-3 size-4 -translate-y-1/2" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden>
        <path d="M4 6l4 4 4-4" />
      </svg>
    </span>
  );
}
