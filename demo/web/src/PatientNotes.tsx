import type { Analysis } from "./api";
import { CopyButton, SourceLink } from "./Panels";

export type AnalysisState = { status: "loading" } | { status: "error"; message: string } | { status: "done"; data: Analysis };

export function PatientNotes({ analysis }: { analysis: AnalysisState }) {
  if (analysis.status === "loading") {
    return (
      <section aria-live="polite" className="mt-10 border-t border-line pt-8 text-muted">
        Jazykový model hľadá v texte odborné výrazy, štatistiku a príznaky a výrazy vyhľadáva vo Wikipédii…
      </section>
    );
  }
  if (analysis.status === "error") {
    return (
      <section role="alert" className="mt-10 border-t border-line pt-8 text-alert">
        Vysvetlenia sa nepodarilo pripraviť: {analysis.message}
      </section>
    );
  }

  const { terminy, statistika, otazky, model, pre_mna } = analysis.data;
  const explained = terminy.filter((t) => t.vysvetlenie);
  const meaning = [
    ["Čo to znamená", pre_mna.co_znamena],
    ["Komu je to dôležité", pre_mna.komu_dolezite],
    ["Je dôvod na obavy?", pre_mna.obavy],
  ].filter(([, text]) => text.trim());

  return (
    <>
      {meaning.length > 0 && (
        <section className="mt-10 border-t border-line pt-8">
          <h2 className="label">Čo to znamená pre mňa</h2>
          <dl className="mt-5 grid gap-x-10 gap-y-5 text-[17px] leading-snug md:grid-cols-3">
            {meaning.map(([title, text]) => (
              <div key={title}>
                <dt className="font-bold">{title}</dt>
                <dd className="mt-1">{text}</dd>
              </div>
            ))}
          </dl>
          <p className="mt-4 text-[15px] text-muted">Je to všeobecné zhrnutie textu, nie posúdenie vášho zdravotného stavu. O svojej situácii sa poraďte s lekárom.</p>
        </section>
      )}
      {statistika.length > 0 && (
        <section className="mt-10 border-t border-line pt-8">
          <h2 className="label">Čísla a štatistika po ľudsky</h2>
          <dl className="mt-5 grid gap-x-10 gap-y-4 text-[17px] leading-snug md:grid-cols-2">
            {statistika.map((note, index) => (
              <div key={index}>
                <dt className="font-bold">{note.povodne}</dt>
                <dd className="mt-0.5">{note.vysvetlenie}</dd>
              </div>
            ))}
          </dl>
        </section>
      )}
      <section className="mt-10 grid gap-10 border-t border-line pt-8 lg:grid-cols-2 lg:gap-0">
        <div className="lg:border-r lg:border-line lg:pr-10">
          <h2 className="label">Vysvetlenie výrazov</h2>
          {explained.length ? (
            <dl className="mt-5 space-y-4 text-[17px] leading-snug">
              {explained.map((item) => (
                <div key={item.termin}>
                  <dt className="font-bold">{item.termin}</dt>
                  <dd className="mt-0.5">
                    {item.vysvetlenie}
                    {item.zdroj && <SourceLink source={item.zdroj} />}
                  </dd>
                </div>
              ))}
            </dl>
          ) : (
            <p className="mt-5 text-muted">Pre výrazy v texte sa vo Wikipédii nenašlo vhodné vysvetlenie.</p>
          )}
          {terminy.length > explained.length && (
            <p className="mt-4 text-[15px] text-muted">
              Bez vysvetlenia: {terminy.filter((t) => !t.vysvetlenie).map((t) => t.termin).join(", ")}.
            </p>
          )}
        </div>
        <div className="lg:pl-10">
          <div className="flex items-center justify-between gap-4">
            <h2 className="label">Na čo sa opýtať lekára</h2>
            <CopyButton text={otazky.map((question) => `- ${question}`).join("\n")} label="Kopírovať otázky" />
          </div>
          <ul className="mt-5 space-y-3 text-[17px] leading-snug">
            {otazky.map((question) => (
              <li key={question} className="flex gap-3">
                <span className="mt-[7px] size-2 shrink-0 rounded-full bg-green" aria-hidden />
                {question}
              </li>
            ))}
          </ul>
          <p className="mt-6 text-[15px] text-muted">Otázky si skopírujte a vezmite na najbližšiu návštevu. Aplikácia nenahrádza radu lekára.</p>
        </div>
      </section>
      <p className="mt-4 text-[15px] text-muted">
        Výrazy, štatistiku, príznaky a otázky pripravil jazykový model {model}. Výrazy vysvetľuje iba podľa úryvku z Wikipédie, ktorý je uvedený ako zdroj.
      </p>
    </>
  );
}
