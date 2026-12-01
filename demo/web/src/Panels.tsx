import { useEffect, useRef, useState } from "react";
import type { SimplifyResult, TermInfo } from "./api";
import { paragraphs } from "./findings";
import { toDigits } from "./numbers";
import { addedNumbers } from "./textStats";

const POPOVER_WIDTH = 300;

function Term({ word, info }: { word: string; info: TermInfo }) {
  const [at, setAt] = useState<{ left: number; top: number } | null>(null);
  const ref = useRef<HTMLSpanElement>(null);
  const buttonRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!at) return;
    const close = (event: Event) => {
      if (event instanceof KeyboardEvent) {
        if (event.key !== "Escape") return;
        buttonRef.current?.focus();
      } else if (event.type === "mousedown" && ref.current?.contains(event.target as Node)) return;
      setAt(null);
    };
    document.addEventListener("mousedown", close);
    document.addEventListener("keydown", close);
    window.addEventListener("scroll", close, true);
    window.addEventListener("resize", close);
    return () => {
      document.removeEventListener("mousedown", close);
      document.removeEventListener("keydown", close);
      window.removeEventListener("scroll", close, true);
      window.removeEventListener("resize", close);
    };
  }, [at]);

  function toggle() {
    if (at || !buttonRef.current) return setAt(null);
    const rect = buttonRef.current.getBoundingClientRect();
    const width = Math.min(POPOVER_WIDTH, window.innerWidth - 32);
    setAt({ left: Math.max(16, Math.min(rect.left, window.innerWidth - width - 16)), top: rect.bottom + 8 });
  }

  return (
    <span ref={ref}>
      <button
        ref={buttonRef}
        type="button"
        aria-expanded={Boolean(at)}
        onClick={toggle}
        className="term cursor-help underline decoration-dotted decoration-1 underline-offset-4"
      >
        {word}
      </button>
      {at && (
        <span
          role="tooltip"
          style={{ left: at.left, top: at.top, width: Math.min(POPOVER_WIDTH, window.innerWidth - 32) }}
          className="fixed z-20 block rounded border border-line bg-surface p-3 text-[15px] leading-snug shadow-[0_8px_24px_rgba(0,0,0,0.12)]"
        >
          <strong className="block">{info.termin}</strong>
          {info.vysvetlenie || "Vo Wikipédii sme k tomuto výrazu nenašli vhodné vysvetlenie."}
          {info.zdroj && <SourceLink source={info.zdroj} />}
        </span>
      )}
    </span>
  );
}

export function SourceLink({ source }: { source: NonNullable<TermInfo["zdroj"]> }) {
  return (
    <a href={source.url} target="_blank" rel="noreferrer" className="mt-2 block text-[14px] font-semibold text-green underline underline-offset-2">
      Zdroj: Wikipédia{source.jazyk === "en" ? " (anglická)" : ""} – {source.nazov}
    </a>
  );
}

function escape(text: string) {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function Marked({ text, terms }: { text: string; terms: TermInfo[] }) {
  if (!terms.length) return <>{text}</>;
  const pattern = new RegExp(`(?<![A-Za-z])(${[...terms].sort((a, b) => b.termin.length - a.termin.length).map((t) => escape(t.termin)).join("|")})(?![A-Za-z])`, "gi");
  const lookup = new Map(terms.map((t) => [t.termin.toLowerCase(), t]));
  return (
    <>
      {text.split(pattern).map((part, index) => {
        const info = index % 2 === 1 ? lookup.get(part.toLowerCase()) : undefined;
        return info ? <Term key={index} word={part} info={info} /> : <span key={index}>{part}</span>;
      })}
    </>
  );
}

export function SourceBody({ source, result, terms }: { source: string; result: SimplifyResult; terms: TermInfo[] }) {
  return (
    <div className="space-y-4">
      {paragraphs(source, result).map((group, index) => (
        <p key={index}>
          {group.map((item, position) => (
            <span key={position}>
              {item.status === "deleted" ? <span className="removed">{item.source}</span> : <Marked text={item.source} terms={terms} />}{" "}
            </span>
          ))}
        </p>
      ))}
    </div>
  );
}

function WithNumbers({ text, added }: { text: string; added: Set<string> }) {
  return (
    <>
      {text.split(/(\d+(?:[.,]\d+)*%?)/).map((part, index) =>
        added.has(part) ? (
          <span key={index} className="new-number" title="Toto číslo v pôvodnom texte nie je">
            {part}
          </span>
        ) : (
          <span key={index}>{part}</span>
        ),
      )}
    </>
  );
}

export function OutputBody({ source, result }: { source: string; result: SimplifyResult }) {
  const added = new Set(addedNumbers(source, result.simplified));
  const groups = paragraphs(source, result)
    .map((group) => toDigits(group.filter((item) => item.output).map((item) => item.output).join(" ")))
    .filter(Boolean);
  if (!groups.length) return <p className="text-muted">Model by celý text vynechal.</p>;
  return (
    <div className="space-y-4">
      {groups.map((text, index) => (
        <p key={index}>
          <WithNumbers text={text} added={added} />
        </p>
      ))}
    </div>
  );
}

export function CopyButton({ text, label }: { text: string; label: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <button
      type="button"
      disabled={!text.trim()}
      onClick={() =>
        navigator.clipboard.writeText(text).then(() => {
          setCopied(true);
          setTimeout(() => setCopied(false), 1500);
        })
      }
      title={copied ? "Skopírované" : label}
      aria-label={label}
      className="rounded p-1 text-muted hover:bg-page hover:text-ink disabled:opacity-40"
    >
      {copied ? (
        <svg viewBox="0 0 20 20" className="size-5" fill="none" stroke="currentColor" strokeWidth="2">
          <path d="M4 10.5l4 4 8-9" />
        </svg>
      ) : (
        <svg viewBox="0 0 20 20" className="size-5" fill="none" stroke="currentColor" strokeWidth="1.6">
          <rect x="6.5" y="6.5" width="10" height="11" rx="1.5" />
          <path d="M13.5 6.5V4a1.5 1.5 0 0 0-1.5-1.5H5A1.5 1.5 0 0 0 3.5 4v8A1.5 1.5 0 0 0 5 13.5h1.5" />
        </svg>
      )}
    </button>
  );
}
