const PATHS = [
  "M250 228 H300 C340 228 362 248 392 271 C415 287 430 294 446 294 H600 V336 H446 C415 336 392 326 370 310 C348 293 330 270 300 270 H250 Z",
  "M250 391 H300 C330 391 348 378 370 362 C392 348 415 357 446 357 H600 V399 H446 C430 399 415 402 392 417 C362 436 340 433 300 433 H250 Z",
  "M250 312 H310 C340 312 362 326 390 340 C362 349 340 355 310 355 H250 Z",
];

function LogoMark({ className = "" }: { className?: string }) {
  return (
    <svg viewBox="238 168 374 374" className={className} aria-hidden>
      <g fill="var(--logo)">
        {PATHS.map((d) => (
          <path key={d} d={d} />
        ))}
        <rect x="443" y="187" width="66" height="56" rx="10" />
        <rect x="340" y="459" width="30" height="64" rx="9" />
      </g>
      <path d="M475 262 V440 C475 478 456 491 420 491 H352" fill="none" stroke="var(--logo)" strokeWidth="66" strokeLinejoin="round" />
    </svg>
  );
}

export function Logo() {
  return (
    <span className="flex items-center gap-2.5">
      <LogoMark className="size-10" />
      <span className="text-[29px] leading-none font-extrabold tracking-tight text-[#14181f]" style={{ fontFamily: '"Nunito", system-ui, sans-serif' }}>
        jednoducho
      </span>
    </span>
  );
}
