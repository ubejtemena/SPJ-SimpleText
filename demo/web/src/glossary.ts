const ENTRIES: [string[], string][] = [
  [["rct", "rcts", "randomised", "randomized", "randomisation", "randomization"], "Randomizovaná štúdia: ľudí náhodne rozdelia do skupín, napríklad na tých, čo dostanú liek, a tých, čo nie. Je to najspoľahlivejší typ výskumu liečby."],
  [["trial", "trials"], "Klinické skúšanie: výskum, v ktorom sa liečba skúša na ľuďoch podľa presných pravidiel."],
  [["placebo"], "Neúčinná náhrada lieku, napríklad tabletka bez účinnej látky. Pomáha zistiť, či liek naozaj účinkuje."],
  [["comparator"], "To, s čím sa liečba v štúdii porovnáva: iný liek, placebo alebo žiadna liečba."],
  [["intervention", "interventions"], "Liečba alebo opatrenie, ktoré sa v štúdii skúma."],
  [["anticoagulant", "anticoagulants", "anticoagulation"], "Liek na riedenie krvi. Bráni tvorbe krvných zrazenín."],
  [["vka"], "Antagonista vitamínu K, druh lieku na riedenie krvi, napríklad warfarín."],
  [["doac", "doacs"], "Priamo pôsobiaci liek na riedenie krvi užívaný ústami, napríklad apixabán alebo rivaroxabán."],
  [["antagonist", "antagonists"], "Látka, ktorá blokuje účinok inej látky v tele."],
  [["apixaban", "rivaroxaban", "warfarin", "dabigatran", "edoxaban"], "Liek na riedenie krvi."],
  [["prophylaxis", "prophylactic"], "Predchádzanie chorobe: liečba, ktorá sa podáva skôr, než choroba vznikne."],
  [["placebo-controlled"], "Štúdia, v ktorej jedna skupina dostáva placebo, aby sa dal porovnať skutočný účinok lieku."],
  [["citation", "citations"], "Odkaz na odborný článok. Autori prehľadu najprv našli veľa článkov a potom vybrali tie vhodné."],
  [["inclusion"], "Zahrnutie do prehľadu. Kritériá zahrnutia určujú, ktoré štúdie sa použili."],
  [["criteria"], "Pravidlá, podľa ktorých sa rozhoduje, napríklad ktoré štúdie alebo ktorí pacienti sa zaradia."],
  [["cohort"], "Skupina ľudí, ktorú vedci sledujú dlhší čas."],
  [["mortality"], "Úmrtnosť: koľko ľudí zomrelo za určitý čas."],
  [["morbidity"], "Chorobnosť: ako často sa choroba alebo jej komplikácie vyskytujú."],
  [["comorbidity", "comorbidities"], "Ďalšia dlhodobá choroba, ktorú má človek popri hlavnej chorobe."],
  [["hypertension"], "Vysoký krvný tlak."],
  [["antihypertensive"], "Liek alebo liečba na zníženie krvného tlaku."],
  [["systolic"], "Horná hodnota krvného tlaku, keď srdce vypudzuje krv."],
  [["diastolic"], "Dolná hodnota krvného tlaku, keď srdce odpočíva medzi úderami."],
  [["myocardial"], "Týkajúci sa srdcového svalu. Infarkt myokardu je srdcový infarkt."],
  [["infarction"], "Odumretie časti tkaniva pre nedostatok krvi. Infarkt myokardu je srdcový infarkt."],
  [["cardiovascular"], "Týkajúci sa srdca a ciev."],
  [["efficacy", "effectiveness"], "Účinnosť: ako dobre liečba funguje."],
  [["adverse"], "Nežiaduci. Nežiaduce účinky sú vedľajšie účinky liečby."],
  [["dichotomous"], "Výsledok s dvoma možnosťami, napríklad zlepšil sa alebo nezlepšil."],
  [["median"], "Stredná hodnota: polovica ľudí mala menej a polovica viac."],
  [["iqr"], "Medzikvartilové rozpätie: rozsah, v ktorom bola stredná polovica výsledkov."],
  [["ci"], "Interval spoľahlivosti: rozsah, v ktorom sa skutočný výsledok s veľkou pravdepodobnosťou nachádza."],
  [["blinding", "blinded"], "Zaslepenie: pacienti alebo lekári nevedia, kto dostal liek a kto placebo, aby to neovplyvnilo výsledky."],
  [["bias"], "Skreslenie: chyba v štúdii, pre ktorú môžu výsledky vyzerať lepšie alebo horšie, ako v skutočnosti sú."],
  [["certainty"], "Istota dôkazov: nakoľko môžeme výsledkom veriť. Pri nízkej istote sa výsledok môže v ďalšom výskume zmeniť."],
  [["heterogeneity"], "Rozdiely medzi výsledkami štúdií. Veľké rozdiely znižujú istotu záveru."],
  [["outcome", "outcomes", "endpoint", "endpoints"], "Výsledok, ktorý sa v štúdii meria, napríklad či sa pacientovi uľavilo."],
  [["meta-analysis", "meta-analyses"], "Štatistické spojenie výsledkov viacerých štúdií do jedného výsledku."],
  [["systematic"], "Systematický prehľad zhŕňa všetky dostupné štúdie na danú tému podľa presných pravidiel."],
  [["chronic"], "Dlhodobý, trvajúci mesiace alebo roky."],
  [["acute"], "Náhly a krátkodobý."],
  [["incidence"], "Koľko nových prípadov choroby pribudne za určitý čas."],
  [["prevalence"], "Koľko ľudí má chorobu v danom čase."],
  [["intravenous", "intravenously"], "Podávaný priamo do žily."],
  [["oral", "orally"], "Užívaný ústami, napríklad ako tableta."],
  [["respiratory"], "Týkajúci sa dýchania a dýchacích ciest."],
  [["gastrointestinal"], "Týkajúci sa žalúdka a čriev."],
  [["pharmacological"], "Týkajúci sa liekov."],
];

const LOOKUP = new Map<string, string>();
for (const [words, explanation] of ENTRIES) for (const word of words) LOOKUP.set(word, explanation);

export function normalizeTerm(token: string): string {
  return token.replace(/^[^A-Za-z]+|[^A-Za-z-]+$/g, "").toLowerCase();
}

function lookup(key: string): string | undefined {
  return LOOKUP.get(key) ?? (key.endsWith("s") ? LOOKUP.get(key.slice(0, -1)) : undefined);
}

export function explain(token: string): string | undefined {
  const key = normalizeTerm(token);
  return lookup(key) ?? key.split("-").filter((part) => part.length > 2).map(lookup).find(Boolean);
}

export function glossaryFor(text: string): { term: string; explanation: string }[] {
  const seen = new Map<string, { term: string; explanation: string }>();
  for (const token of text.match(/\S+/g) ?? []) {
    const explanation = explain(token);
    const term = normalizeTerm(token);
    if (explanation && !seen.has(explanation)) seen.set(explanation, { term, explanation });
  }
  return [...seen.values()];
}
