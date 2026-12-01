import { useState } from "react";
import { audienceVersion, type Audience } from "./api";
import { CopyButton } from "./Panels";

const OPTIONS: [Audience, string][] = [
  ["dieta", "Pre dieťa"],
  ["dospely", "Pre dospelého"],
  ["student", "Pre študenta medicíny"],
];

type Version = { status: "loading" } | { status: "error"; message: string } | { status: "done"; text: string; model: string };

export function AudienceVersions({ source }: { source: string }) {
  const [active, setActive] = useState<Audience | null>(null);
  const [versions, setVersions] = useState<Partial<Record<Audience, Version>>>({});

  function choose(audience: Audience) {
    setActive(audience);
    if (versions[audience] && versions[audience]!.status !== "error") return;
    setVersions((all) => ({ ...all, [audience]: { status: "loading" } }));
    audienceVersion(source, audience)
      .then((r) => setVersions((all) => ({ ...all, [audience]: { status: "done", text: r.text, model: r.model } })))
      .catch((error: Error) => setVersions((all) => ({ ...all, [audience]: { status: "error", message: error.message } })));
  }

  const current = active ? versions[active] : undefined;

  return (
    <section className="mt-10 border-t border-line pt-8">
      <div className="flex flex-wrap items-center gap-x-6 gap-y-3">
        <h2 className="label">Vysvetlenie po slovensky</h2>
        <div role="radiogroup" aria-label="Pre koho" className="flex flex-wrap overflow-hidden rounded border border-line bg-surface text-[17px]">
          {OPTIONS.map(([value, label]) => (
            <button
              key={value}
              type="button"
              role="radio"
              aria-checked={active === value}
              onClick={() => choose(value)}
              className={`px-5 py-2 ${active === value ? "bg-green text-white" : "hover:bg-page"}`}
            >
              {label}
            </button>
          ))}
        </div>
        {current?.status === "done" && <CopyButton text={current.text} label="Kopírovať vysvetlenie" />}
      </div>
      <div aria-live="polite" className="reading mt-5 max-w-3xl text-[19px] leading-[1.6]">
        {!current && <p className="text-muted">Vyberte, pre koho má byť text vysvetlený. Pripraví ho jazykový model z pôvodného textu.</p>}
        {current?.status === "loading" && <p className="text-muted">Jazykový model píše vysvetlenie…</p>}
        {current?.status === "error" && <p className="text-alert">{current.message}</p>}
        {current?.status === "done" && (
          <>
            {current.text.split(/\n\s*\n/).map((part, index) => (
              <p key={index} className="mt-3 first:mt-0 whitespace-pre-line">
                {part}
              </p>
            ))}
            <p className="mt-4 text-[15px] text-muted">Text vytvoril jazykový model {current.model}, nie náš natrénovaný model. Môže obsahovať chyby, overte ho v pôvodnom texte.</p>
          </>
        )}
      </div>
    </section>
  );
}
