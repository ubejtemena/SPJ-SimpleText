import { CopyButton } from "./Panels";
import { glossaryFor, explain, normalizeTerm } from "./glossary";
import { isJargon } from "./textStats";

const RULES: [RegExp, string][] = [
  [/\b(anticoagula\w*|warfarin|apixaban|rivaroxaban|dabigatran|edoxaban|vkas?|doacs?|bleeding)\b/i, "Aké mám pri tomto lieku riziko krvácania a na čo si mám dávať pozor?"],
  [/\b(adverse|side[- ]effects?|harms?|complications?|toxicity)\b/i, "Aké vedľajšie účinky môžem čakať a čo mám robiť, keď sa objavia?"],
  [/\b(hypertension|blood pressure|systolic|diastolic|antihypertensive)\b/i, "Aký krvný tlak je pre mňa cieľový a ako často si ho mám merať?"],
  [/\b(surgery|surgical|operation|operative)\b/i, "Aké sú výhody a riziká operácie oproti inej liečbe?"],
  [/\b(dose|dosage|doses|mg|daily)\b/i, "Akú dávku mám užívať, ako dlho a čo mám robiť, keď dávku vynechám?"],
  [/\b(mortality|death|deaths|died|survival)\b/i, "Čo tieto údaje o úmrtnosti znamenajú pre mňa?"],
  [/\b(low|very low|moderate)[- ](certainty|quality)\b/i, "Výsledky majú nízku istotu. Môže sa odporúčanie ešte zmeniť?"],
  [/\b(trials?|rcts?|randomi[sz]ed|studies|review)\b/i, "Týka sa tento výskum aj ľudí ako ja, napríklad v mojom veku a s mojimi chorobami?"],
];

const ALWAYS = "Je táto liečba vhodná práve pre mňa a aké mám iné možnosti?";

function questionsFor(text: string): string[] {
  const questions = RULES.filter(([pattern]) => pattern.test(text)).map(([, question]) => question);
  const unknown = [
    ...new Set(
      (text.match(/\S+/g) ?? [])
        .filter((token) => isJargon(token) && !explain(token))
        .map((token) => token.replace(/^[^A-Za-z]+|[^A-Za-z]+$/g, "")),
    ),
  ].slice(0, 2);
  return [...questions.slice(0, 4), ...unknown.map((term) => `Čo znamená výraz „${term}“?`), ALWAYS];
}

export function PatientNotes({ source }: { source: string }) {
  const glossary = glossaryFor(source);
  const questions = questionsFor(source);
  const display = (term: string) => {
    const word = (source.match(/\S+/g) ?? []).find((token) => normalizeTerm(token) === term) ?? term;
    return word.replace(/^[^A-Za-z]+|[^A-Za-z-]+$/g, "");
  };

  return (
    <section className="mt-10 grid gap-10 border-t border-line pt-8 lg:grid-cols-2 lg:gap-0">
      <div className="lg:border-r lg:border-line lg:pr-10">
        <h2 className="label">Vysvetlenie výrazov</h2>
        {glossary.length ? (
          <dl className="mt-5 space-y-4 text-[17px] leading-snug">
            {glossary.slice(0, 10).map((item) => (
              <div key={item.term}>
                <dt className="inline font-bold">{display(item.term)}</dt>
                <dd className="inline">: {item.explanation}</dd>
              </div>
            ))}
          </dl>
        ) : (
          <p className="mt-5 text-muted">V texte sme nenašli výrazy, ktoré máme vo výkladovom slovníku.</p>
        )}
      </div>
      <div className="lg:pl-10">
        <div className="flex items-center justify-between gap-4">
          <h2 className="label">Na čo sa opýtať lekára</h2>
          <CopyButton text={questions.map((question) => `- ${question}`).join("\n")} label="Kopírovať otázky" />
        </div>
        <ul className="mt-5 space-y-3 text-[17px] leading-snug">
          {questions.map((question) => (
            <li key={question} className="flex gap-3">
              <span className="mt-[7px] size-2 shrink-0 rounded-full bg-green" aria-hidden />
              {question}
            </li>
          ))}
        </ul>
        <p className="mt-6 text-[15px] text-muted">Otázky si skopírujte a vezmite na najbližšiu návštevu. Aplikácia nenahrádza radu lekára.</p>
      </div>
    </section>
  );
}
