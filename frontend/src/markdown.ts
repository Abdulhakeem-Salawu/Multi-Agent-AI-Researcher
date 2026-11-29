const SAFE_LINK_PROTOCOLS = new Set(["http:", "https:", "mailto:"]);

function escapeHtml(value: string): string {
  return value
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function safeHref(value: string): string | null {
  const candidate = value
    .trim()
    .replace(/&amp;/g, "&")
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">");
  if (!candidate) return null;

  try {
    const parsed = new URL(candidate, "https://markdown.local");
    if (!SAFE_LINK_PROTOCOLS.has(parsed.protocol)) return null;
    if (parsed.origin === "https://markdown.local" && !candidate.startsWith("/")) return null;
    return escapeHtml(candidate);
  } catch {
    return null;
  }
}

function renderInline(source: string): string {
  let value = escapeHtml(source);
  const protectedParts: string[] = [];

  const protect = (html: string): string => {
    const token = `\u0000INLINE${protectedParts.length}\u0000`;
    protectedParts.push(html);
    return token;
  };

  value = value.replace(/`([^`]+)`/g, (_match, code: string) =>
    protect(`<code>${code}</code>`),
  );

  value = value.replace(
    /\[([^\]]+)\]\((https?:\/\/[^\s)]+|mailto:[^\s)]+)(?:\s+"([^"]*)")?\)/g,
    (_match, label: string, href: string, title?: string) => {
      const safe = safeHref(href);
      if (!safe) return label;
      const titleAttribute = title ? ` title="${escapeHtml(title)}"` : "";
      return protect(
        `<a href="${safe}" target="_blank" rel="noopener noreferrer"${titleAttribute}>${label}</a>`,
      );
    },
  );

  value = value.replace(/\*\*([^*\n][\s\S]*?)\*\*/g, "<strong>$1</strong>");
  value = value.replace(/__([^_\n][\s\S]*?)__/g, "<strong>$1</strong>");
  value = value.replace(/~~([^~\n][\s\S]*?)~~/g, "<del>$1</del>");
  value = value.replace(/(^|[\s([{])\*([^*\n][^*\n]*?)\*(?=$|[\s).,!?:;\]}])/g, "$1<em>$2</em>");
  value = value.replace(/(^|[\s([{])_([^_\n][^_\n]*?)_(?=$|[\s).,!?:;\]}])/g, "$1<em>$2</em>");

  return value.replace(/\u0000INLINE(\d+)\u0000/g, (_match, index: string) =>
    protectedParts[Number(index)] ?? "",
  );
}

function isUnorderedListLine(line: string): boolean {
  return /^\s*[-+*]\s+/.test(line);
}

function isOrderedListLine(line: string): boolean {
  return /^\s*\d+[.)]\s+/.test(line);
}

function isBlockStart(lines: string[], index: number): boolean {
  const line = lines[index] ?? "";
  return (
    /^\s{0,3}#{1,6}\s+/.test(line) ||
    /^\s{0,3}>\s?/.test(line) ||
    /^\s{0,3}```/.test(line) ||
    /^\s{0,3}(?:---+|___+|\*\*\*+)\s*$/.test(line) ||
    isUnorderedListLine(line) ||
    isOrderedListLine(line)
  );
}

function isTableSeparator(line: string): boolean {
  const cells = splitTableCells(line);
  return cells.length > 0 && cells.every((cell) => /^:?-{3,}:?$/.test(cell.replace(/\s/g, "")));
}

function splitTableCells(line: string): string[] {
  const trimmed = line.trim().replace(/^\|/, "").replace(/\|$/, "");
  return trimmed.split("|").map((cell) => cell.trim());
}

function renderBlocks(source: string): string {
  const lines = source.replace(/\r\n?/g, "\n").split("\n");
  const html: string[] = [];
  let index = 0;

  while (index < lines.length) {
    const line = lines[index] ?? "";

    if (!line.trim()) {
      index += 1;
      continue;
    }

    const fence = line.match(/^\s{0,3}```([^\s`]*)\s*$/);
    if (fence) {
      const language = fence[1] ? ` class="language-${escapeHtml(fence[1])}"` : "";
      index += 1;
      const code: string[] = [];
      while (index < lines.length && !/^\s{0,3}```\s*$/.test(lines[index] ?? "")) {
        code.push(lines[index] ?? "");
        index += 1;
      }
      if (index < lines.length) index += 1;
      html.push(`<pre><code${language}>${escapeHtml(code.join("\n"))}</code></pre>`);
      continue;
    }

    if (
      line.includes("|") &&
      index + 1 < lines.length &&
      isTableSeparator(lines[index + 1] ?? "")
    ) {
      const headerCells = splitTableCells(line);
      const separatorCells = splitTableCells(lines[index + 1] ?? "");
      const alignments = separatorCells.map((cell) =>
        cell.startsWith(":") && cell.endsWith(":")
          ? "center"
          : cell.endsWith(":")
            ? "right"
            : "left",
      );
      const header = headerCells
        .map((cell, cellIndex) =>
          `<th style="text-align:${alignments[cellIndex] ?? "left"}">${renderInline(cell)}</th>`,
        )
        .join("");
      const bodyRows: string[] = [];
      index += 2;
      while (index < lines.length && (lines[index] ?? "").includes("|") && (lines[index] ?? "").trim()) {
        const cells = splitTableCells(lines[index] ?? "");
        const row = headerCells
          .map((_cell, cellIndex) =>
            `<td style="text-align:${alignments[cellIndex] ?? "left"}">${renderInline(cells[cellIndex] ?? "")}</td>`,
          )
          .join("");
        bodyRows.push(`<tr>${row}</tr>`);
        index += 1;
      }
      html.push(
        `<div class="markdown-table-wrap"><table><thead><tr>${header}</tr></thead><tbody>${bodyRows.join("")}</tbody></table></div>`,
      );
      continue;
    }

    const heading = line.match(/^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$/);
    if (heading) {
      const level = heading[1]?.length ?? 2;
      html.push(`<h${level}>${renderInline(heading[2] ?? "")}</h${level}>`);
      index += 1;
      continue;
    }

    if (/^\s{0,3}(?:---+|___+|\*\*\*+)\s*$/.test(line)) {
      html.push("<hr>");
      index += 1;
      continue;
    }

    if (/^\s{0,3}>\s?/.test(line)) {
      const quote: string[] = [];
      while (index < lines.length && /^\s{0,3}>\s?/.test(lines[index] ?? "")) {
        quote.push((lines[index] ?? "").replace(/^\s{0,3}>\s?/, ""));
        index += 1;
      }
      html.push(`<blockquote>${renderBlocks(quote.join("\n"))}</blockquote>`);
      continue;
    }

    if (isUnorderedListLine(line) || isOrderedListLine(line)) {
      const ordered = isOrderedListLine(line);
      const tag = ordered ? "ol" : "ul";
      const items: string[] = [];
      while (index < lines.length) {
        const current = lines[index] ?? "";
        const matches = ordered
          ? current.match(/^\s*\d+[.)]\s+(.*)$/)
          : current.match(/^\s*[-+*]\s+(.*)$/);
        if (!matches) break;

        const itemLines = [matches[1] ?? ""];
        index += 1;
        while (index < lines.length) {
          const continuation = lines[index] ?? "";
          if (!continuation.trim() || isUnorderedListLine(continuation) || isOrderedListLine(continuation)) break;
          if (isBlockStart(lines, index)) break;
          if (/^\s{2,}\S/.test(continuation)) {
            itemLines.push(continuation.trim());
            index += 1;
          } else {
            break;
          }
        }
        items.push(`<li>${renderBlocks(itemLines.join("\n"))}</li>`);
      }
      html.push(`<${tag}>${items.join("")}</${tag}>`);
      continue;
    }

    const paragraph = [line.trim()];
    index += 1;
    while (index < lines.length && (lines[index] ?? "").trim() && !isBlockStart(lines, index)) {
      paragraph.push((lines[index] ?? "").trim());
      index += 1;
    }
    html.push(`<p>${renderInline(paragraph.join(" "))}</p>`);
  }

  return html.join("\n");
}

/**
 * Render model-authored Markdown as a small, safe subset of HTML.
 * Raw HTML is escaped and links are restricted to safe protocols.
 */
export function renderMarkdown(markdown: string | null | undefined): string {
  if (!markdown) return "";
  return renderBlocks(markdown);
}
