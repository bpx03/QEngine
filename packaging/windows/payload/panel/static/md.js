// Small markdown renderer for the chat: code blocks with a copy button, inline code, bold, italic, links, headings, lists,
// quotes, tables, rules, and with { math: true } formulas by the bundled KaTeX. Everything is HTML-escaped first; links only http(s).
"use strict";
(function () {
  function esc(s) {
    return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  function unesc(s) {
    return s.replace(/&quot;/g, '"').replace(/&gt;/g, ">").replace(/&lt;/g, "<").replace(/&amp;/g, "&");
  }

  // Finished pieces of HTML are kept aside, "\u0000n\u0000" stands for the n-th in the text (no other \u0000 is in it): nothing formats them again
  const KEPT = /\u0000(\d+)\u0000/g;

  // ---- formulas: $...$, \(...\), $$...$$ and \[...\] become kept pieces before anything else is read, but for code, links and quotes
  // (a quote is rendered on its own). What KaTeX cannot read stays as it was written.
  const FENCE = /^\s*(```|~~~)\s*([\w+#.-]*)\s*$/;
  const QUOTE = /^\s*&gt;\s?/;
  const fenceEnd = (mark) => new RegExp("^\\s*" + mark + "\\s*$");
  const MARKS = /\\[^\n`]|`[^`\n]+`|\]\(https?:\/\/[^\s)]{1,2000}\)|\$\$?|\n(?=[ \t]*(\n)?)/g;
  const CLOSE = { "$$": "$$", "\\[": "\\]", "\\(": "\\)" };
  const MAX_TEX = 5000;                                      // characters: a longer formula stays text
  const TOO_BIG = /:-?(?:[3-9]\d\d|\d{4,})(?:\.\d+)?em/;     // a size of 300 em or more in the result: \raisebox{-9999em}{x}
  // A formula that defines macros: short, and few of them used. KaTeX counts the uses, not what they become: 4,000 characters made of one long macro took minutes
  const DEFINES = /\\(?:[egx]?def|(?:re)?newcommand|providecommand)(?![A-Za-z@])/;
  const done = new Map();                                    // the formulas made last: a reply is rendered again with every piece that comes
  let doneSize = 0;                                          // characters of them

  function formula(tex, display) {
    const key = (display ? "$$" : "$") + tex;
    let h = done.get(key);
    if (h === undefined) {
      h = "";
      const defines = DEFINES.test(tex);
      if (tex.length <= (defines ? 400 : MAX_TEX)) {
        try {
          h = window.katex.renderToString(unesc(tex), { displayMode: display, throwOnError: false, strict: "ignore", trust: false, maxSize: 50, maxExpand: defines ? 50 : 500 });
        } catch (e) { /* too deep */ }
        if (h.startsWith('<span class="katex-error"') || TOO_BIG.test(h)) h = "";
      }
      if (doneSize > 5e7) { done.clear(); doneSize = 0; }     // (by size: a limit of 1,000 formulas made a reply with more of them compute all again with every piece)
      done.set(key, h);
      doneSize += key.length + h.length;
    }
    return h;
  }

  // s: lines without code blocks and quotes. last: the reply ends with them, so a formula without its end is still being written
  function cutFormulas(s, last, keep) {
    const marks = [];
    for (const m of s.matchAll(MARKS)) {
      const k = m[0] === "\n" ? (m[1] ? "blank" : "\n") : m[0];
      if (k.length < 3 || k === "blank") marks.push({ k: k, at: m.index });
    }
    const next = {};
    for (let i = marks.length - 1; i >= 0; i--) {            // what comes next of each kind, seen from every mark
      const k = marks[i].k;
      marks[i].end = k in CLOSE ? next[CLOSE[k]] : next.dollar;
      marks[i].blank = next.blank;
      next[k] = i;
      if (k[0] === "$" || k === "\n" || k === "blank") next.dollar = i;
    }
    const raw = (t) => t.replace(/\n/g, "<br>");
    let out = "", pos = 0;
    for (let i = 0; i < marks.length; i++) {
      const a = marks[i], from = a.at + a.k.length;
      if (a.k === "\\$") { out += s.slice(pos, a.at) + "$"; pos = from; continue; }
      const display = a.k === "$$" || a.k === "\\[";
      let b = marks[a.end];
      if (a.k in CLOSE) {
        // an empty line ends it ("$$ is the shell's number"), but not when the opening mark is alone on its line
        const alone = display && /^[ \t]*(\n|$)/.test(s.slice(from, from + 100));
        if (!alone && a.blank !== undefined && !(a.end < a.blank)) continue;
        if (!b) {
          if (!last) continue;
          return out + s.slice(pos, a.at) + keep(raw(s.slice(a.at)));
        }
      } else if (a.k === "$") {
        // not a price ($5 and $10, $10 or 5$) and not a path ($HOME/$USER)
        if (!b || b.k !== "$" || /[\s$]/.test(s[from]) || /^\d[\d.,]*\s+[A-Za-z]{2}/.test(s.slice(from, from + 40)) || /\w/.test(s[a.at - 1] || "") || /\s/.test(s[b.at - 1]) ||
            !/^(?:(?:th|st|nd|rd|s)(?![A-Za-z])|(?![\w{(]))/.test(s.slice(b.at + 1, b.at + 5))) continue;
      } else continue;
      const tex = s.slice(from, b.at), to = b.at + b.k.length;
      if (!tex.trim()) continue;
      const h = formula(tex, display);
      out += s.slice(pos, a.at) + keep(h || raw(s.slice(a.at, to)), display && !!h);
      pos = to;
      i = a.end;
    }
    return out + s.slice(pos);
  }

  function withFormulas(lines, keep) {
    const out = [];
    let run = [];
    const flush = (last) => { if (run.length) for (const l of cutFormulas(run.join("\n"), last, keep).split("\n")) out.push(l); run = []; };
    for (let i = 0; i < lines.length; i++) {
      const fence = lines[i].match(FENCE);
      if (!fence && !QUOTE.test(lines[i])) { run.push(lines[i]); continue; }
      flush(false);
      out.push(lines[i]);
      if (fence) for (const end = fenceEnd(fence[1]); ++i < lines.length;) { out.push(lines[i]); if (end.test(lines[i])) break; }
    }
    flush(true);
    return out;
  }

  function inline(s, keep) {
    // s is already escaped; code spans and the addresses of links are kept aside first so nothing inside them is formatted
    s = s.replace(/`([^`\n]+)`/g, (_, c) => keep("<code>" + c + "</code>"));
    s = s.replace(/\[([^\[\]\n]+)\]\((https?:\/\/[^\s)\u0000]+)\)/g,
      (_, t, u) => keep('<a href="' + u + '" target="_blank" rel="noopener noreferrer">') + t + "</a>");
    s = s.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>").replace(/__([^_\n]+)__/g, "<strong>$1</strong>");
    s = s.replace(/(^|[^*\w])\*([^*\n]+)\*(?!\w)/g, "$1<em>$2</em>").replace(/(^|[^_\w])_([^_\n]+)_(?!\w)/g, "$1<em>$2</em>");
    return s.replace(/~~([^~\n]+)~~/g, "<del>$1</del>");
  }

  function table(rows, keep) {
    const cells = (r) => r.replace(/^\s*\|/, "").replace(/\|\s*$/, "").split("|").map((c) => c.trim());
    let h = "<table><thead><tr>" + cells(rows[0]).map((c) => "<th>" + inline(c, keep) + "</th>").join("") + "</tr></thead><tbody>";
    for (const r of rows.slice(2)) h += "<tr>" + cells(r).map((c) => "<td>" + inline(c, keep) + "</td>").join("") + "</tr>";
    return h + "</tbody></table>";
  }

  // the reply as a list of blocks, each of them one element: what is written goes on at the end, the elements before it can stay
  function blocksOf(src, opts) {
    const kept = [], blocks = new Set();
    const keep = (html, block) => { if (block) blocks.add(kept.length); kept.push(html); return "\u0000" + (kept.length - 1) + "\u0000"; };
    let lines = esc(src || "").replace(/\u0000/g, "").replace(/\r\n?/g, "\n").split("\n");
    if (opts && opts.math && window.katex) lines = withFormulas(lines, keep);
    const out = [];
    let i = 0, para = [];
    const flush = () => { if (para.length) { out.push("<p>" + inline(para.join("\n"), keep).replace(/\n/g, "<br>") + "</p>"); para = []; } };
    while (i < lines.length) {
      const l = lines[i];
      const fence = l.match(FENCE);
      if (fence) {
        flush();
        const code = [], end = fenceEnd(fence[1]);
        i++;
        while (i < lines.length && !end.test(lines[i])) code.push(lines[i++]);
        i++;
        out.push('<div class="code"><div class="code-head"><span>' + (fence[2] || "code") +
          '</span><button class="copy-code" type="button">Copy</button></div><pre><code>' + code.join("\n") + "</code></pre></div>");
        continue;
      }
      let m;
      if ((m = l.match(/^\s*\u0000(\d+)\u0000\s*$/)) && blocks.has(+m[1])) { flush(); out.push(l.trim()); i++; continue; }
      if ((m = l.match(/^(#{1,6})\s+(.*)$/))) { flush(); const n = Math.min(m[1].length + 1, 6); out.push("<h" + n + ">" + inline(m[2], keep) + "</h" + n + ">"); i++; continue; }
      if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(l)) { flush(); out.push("<hr>"); i++; continue; }
      if (/^\s*\|.*\|\s*$/.test(l) && i + 1 < lines.length && /^\s*\|?\s*:?-{2,}/.test(lines[i + 1])) {
        flush();
        const rows = [];
        while (i < lines.length && /^\s*\|.*\|\s*$/.test(lines[i])) rows.push(lines[i++]);
        out.push(table(rows, keep));
        continue;
      }
      if (QUOTE.test(l)) {
        flush();
        const q = [];
        while (i < lines.length && QUOTE.test(lines[i])) q.push(lines[i++].replace(QUOTE, ""));
        out.push("<blockquote>" + keep(render(unesc(q.join("\n")), opts)) + "</blockquote>");   // (escaped again there)
        continue;
      }
      if ((m = l.match(/^(\s*)([-*+]|\d+[.)])\s+(.*)$/))) {
        flush();
        const ordered = /\d/.test(m[2]);
        let items = [];
        while (i < lines.length) {
          const mm = lines[i].match(/^(\s*)([-*+]|\d+[.)])\s+(.*)$/);
          if (mm) { items.push(mm[3]); i++; continue; }
          if (/^\s{2,}\S/.test(lines[i]) && items.length) { items[items.length - 1] += "\n" + lines[i].trim(); i++; continue; }
          break;
        }
        out.push((ordered ? "<ol>" : "<ul>") + items.map((t) => "<li>" + inline(t, keep).replace(/\n/g, "<br>") + "</li>").join("") + (ordered ? "</ol>" : "</ul>"));
        continue;
      }
      if (/^\s*$/.test(l)) { flush(); i++; continue; }
      para.push(l);
      i++;
    }
    flush();
    const whole = (h) => h.replace(KEPT, (_, n) => whole(kept[+n]));   // (a piece may stand in a piece that was kept later)
    return out.map(whole);
  }
  const render = (src, opts) => blocksOf(src, opts).join("");
  window.QEMarkdown = { render: render, blocks: blocksOf, escape: esc };
})();
