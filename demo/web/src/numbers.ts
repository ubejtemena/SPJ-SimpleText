const SMALL: Record<string, number> = {
  zero: 0, one: 1, two: 2, three: 3, four: 4, five: 5, six: 6, seven: 7, eight: 8, nine: 9, ten: 10,
  eleven: 11, twelve: 12, thirteen: 13, fourteen: 14, fifteen: 15, sixteen: 16, seventeen: 17, eighteen: 18, nineteen: 19,
  twenty: 20, thirty: 30, forty: 40, fifty: 50, sixty: 60, seventy: 70, eighty: 80, ninety: 90,
};
const SCALES: Record<string, number> = { hundred: 100, thousand: 1000, million: 1000000 };
const WORD = `(?:${[...Object.keys(SMALL), ...Object.keys(SCALES)].join("|")})`;
const SEQUENCE = new RegExp(`\\b${WORD}(?:(?:\\s+and\\s+|[\\s-]+)${WORD})*\\b`, "gi");

function parse(words: string[]): number {
  let total = 0;
  let current = 0;
  for (const word of words) {
    if (word in SMALL) current += SMALL[word];
    else if (word === "hundred") current = (current || 1) * 100;
    else {
      total += (current || 1) * SCALES[word];
      current = 0;
    }
  }
  return total + current;
}

export function toDigits(text: string): string {
  const replaced = text.replace(SEQUENCE, (match) => {
    const words = match.toLowerCase().split(/[\s-]+/).filter((word) => word !== "and");
    if (words.length === 1 && words[0] === "one") return match;
    return String(parse(words));
  });
  return replaced.replace(/(\d+(?:[.,]\d+)?)\s*(?:per\s?cent|percent)\b/gi, "$1%");
}
