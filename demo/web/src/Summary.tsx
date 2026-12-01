import type { SimplifyResult, TermInfo } from "./api";
import { deletedText, numbersText, termStats, termsText } from "./findings";
import { addedNumbers, formatNumber, readability } from "./textStats";

function Bar({ label, value }: { label: string; value: number }) {
  return (
    <div className="grid grid-cols-[9rem_minmax(0,1fr)_3.5rem] items-center gap-4">
      <span>{label}</span>
      <span className="h-4 bg-[#e5e5e1]">
        <span className="block h-full bg-green" style={{ width: `${Math.max(0, Math.min(100, value))}%` }} />
      </span>
      <span className="text-right tabular-nums">{formatNumber(value, 1)}</span>
    </div>
  );
}

export function Summary({ source, result, terms }: { source: string; result: SimplifyResult; terms: TermInfo[] | null }) {
  const before = readability(source);
  const after = readability(result.simplified);
  const deleted = result.mode === "whole" ? 0 : result.sentences.filter((item) => item.status === "deleted").length;
  const added = addedNumbers(source, result.simplified);
  const stats = terms ? termStats(terms, result.simplified) : null;
  const rows = [
    { name: "Vynechané vety", count: deleted, text: deletedText(deleted), alert: false },
    { name: "Čísla navyše", count: added.length, text: numbersText(added), alert: added.length > 0 },
    { name: "Odborné výrazy", count: stats ? stats.replaced : "–", text: stats ? termsText(stats.replaced, stats.total) : "Čaká sa na analýzu výrazov jazykovým modelom.", alert: false },
  ];

  return (
    <section className="mt-10 grid gap-10 border-t border-line pt-8 lg:grid-cols-[minmax(0,5fr)_minmax(0,8fr)] lg:gap-0">
      <div className="lg:border-r lg:border-line lg:pr-10">
        <h2 className="label">Čitateľnosť (Flesch)</h2>
        {before !== null && after !== null ? (
          <div className="mt-8 space-y-6 text-[17px]">
            <Bar label="Pôvodný text" value={before} />
            <Bar label="Zjednodušený text" value={after} />
          </div>
        ) : (
          <p className="mt-6 text-muted">Na výpočet čitateľnosti chýba text.</p>
        )}
      </div>
      <div className="lg:pl-6">
        <table className="w-full border-collapse text-left">
          <thead>
            <tr className="border-b border-line">
              <th className="label py-3 pr-4">Zistenie</th>
              <th className="label w-24 py-3 pr-4">Počet</th>
              <th className="label py-3">Popis</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row.name} className="border-b border-line align-top">
                <td className="py-3 pr-4 text-[17px] font-bold">{row.name}</td>
                <td className={`py-3 pr-4 text-[17px] tabular-nums ${row.alert ? "font-bold text-alert" : ""}`}>{row.count}</td>
                <td className={`py-3 ${row.alert ? "text-alert" : ""}`}>{row.text}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
