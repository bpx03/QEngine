// Small markdown renderer for the chat (no external library except optional bundled KaTeX for math): code blocks with
// a copy button, inline code, bold, italic, links, headings, lists, quotes, tables, rules, and LaTeX math when
// options.math is true. Everything is HTML-escaped first; links only http(s); KaTeX runs with trust: false.
"use strict";
(function () {
  function esc(s) {
    return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  function unesc(s) {
    return s.replace(/&quot;/g, '"').replace(/&gt;/g, ">").replace(/&lt;/g, "<").replace(/&amp;/g, "&");
  }

  function renderMath(escapedTex, display) {
    if (!window.katex || typeof window.katex.renderToString !== "function") {
      return display ? "<p>" + escapedTex + "</p>" : escapedTex;
    }
    try {
      return window.katex.renderToString(unesc(escapedTex), {
        displayMode: !!display,
        throwOnError: false,
        strict: "ignore",
        trust: false,
      });
    } catch (e) {
      return display ? "<p>" + escapedTex + "</p>" : escapedTex;
    }
  }

  function isEscaped(s, i) {
    let n = 0;
    while (i - 1 - n >= 0 && s[i - 1 - n] === "\\") n++;
    return (n % 2) === 1;
  }

  function extractMath(s, tokens, opts) {
    if (!opts || !opts.math || !window.katex) return s;
    let out = "", i = 0;
    while (i < s.length) {
      const ch = s[i];
      if (ch === "\\" && !isEscaped(s, i) && (s[i + 1] === "(" || s[i + 1] === "[")) {
        const display = s[i + 1] === "[";
        const close = display ? "\\]" : "\\)";
        let j = i + 2;
        while (j < s.length) {
          const k = s.indexOf(close, j);
          if (k < 0) break;
          if (!isEscaped(s, k)) {
            const tex = s.slice(i + 2, k);
            tokens.push(renderMath(tex, display));
            out += "\u0000" + (tokens.length - 1) + "\u0000";
            i = k + 2;
            j = -1;
            break;
          }
          j = k + 1;
        }
        if (j === -1) continue;
      } else if (ch === "$" && !isEscaped(s, i) && s[i + 1] === "$") {
        let j = i + 2;
        while (j < s.length) {
          const k = s.indexOf("$$", j);
          if (k < 0) break;
          if (!isEscaped(s, k)) {
            const tex = s.slice(i + 2, k);
            if (tex.trim()) {
              tokens.push(renderMath(tex, true));
              out += "\u0000" + (tokens.length - 1) + "\u0000";
              i = k + 2;
              j = -1;
              break;
            }
          }
          j = k + 1;
        }
        if (j === -1) continue;
      } else if (ch === "$" && !isEscaped(s, i)) {
        const prev = i > 0 ? s[i - 1] : "";
        const next = i + 1 < s.length ? s[i + 1] : "";
        if (next && !/\s/.test(next) && !/\d/.test(prev) && next !== "$") {
          let j = i + 1;
          while (j < s.length && s[j] !== "\n") {
            if (s[j] === "$" && !isEscaped(s, j)) {
              const before = s[j - 1];
              const after = j + 1 < s.length ? s[j + 1] : "";
              if (!/\s/.test(before) && !/\d/.test(after)) {
                const tex = s.slice(i + 1, j);
                tokens.push(renderMath(tex, false));
                out += "\u0000" + (tokens.length - 1) + "\u0000";
                i = j + 1;
                j = -1;
                break;
              }
            }
            j++;
          }
          if (j === -1) continue;
        }
      }
      out += ch;
      i++;
    }
    return out;
  }

  function inline(s, opts) {
    // s is already escaped; code spans and math are cut out first so nothing inside them is formatted
    const tokens = [];
    s = s.replace(/`([^`\n]+)`/g, (_, c) => { tokens.push("<code>" + c + "</code>"); return "\u0000" + (tokens.length - 1) + "\u0000"; });
    s = extractMath(s, tokens, opts);
    s = s.replace(/\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)/g,
      (_, t, u) => '<a href="' + u + '" target="_blank" rel="noopener noreferrer">' + t + "</a>");
    s = s.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>").replace(/__([^_\n]+)__/g, "<strong>$1</strong>");
    s = s.replace(/(^|[^*\w])\*([^*\n]+)\*(?!\w)/g, "$1<em>$2</em>").replace(/(^|[^_\w])_([^_\n]+)_(?!\w)/g, "$1<em>$2</em>");
    s = s.replace(/~~([^~\n]+)~~/g, "<del>$1</del>");
    return s.replace(/\u0000(\d+)\u0000/g, (_, i) => tokens[+i]);
  }

  function table(rows, opts) {
    const cells = (r) => r.replace(/^\s*\|/, "").replace(/\|\s*$/, "").split("|").map((c) => c.trim());
    let h = "<table><thead><tr>" + cells(rows[0]).map((c) => "<th>" + inline(c, opts) + "</th>").join("") + "</tr></thead><tbody>";
    for (const r of rows.slice(2)) h += "<tr>" + cells(r).map((c) => "<td>" + inline(c, opts) + "</td>").join("") + "</tr>";
    return h + "</tbody></table>";
  }

  function render(src, opts) {
    const math = !!(opts && opts.math && window.katex);
    const lines = esc(src || "").replace(/\r\n?/g, "\n").split("\n");
    let out = "", i = 0, para = [];
    const flush = () => { if (para.length) { out += "<p>" + inline(para.join("\n"), opts).replace(/\n/g, "<br>") + "</p>"; para = []; } };
    while (i < lines.length) {
      const l = lines[i];
      const fence = l.match(/^\s*(```|~~~)\s*([\w+#.-]*)\s*$/);
      if (fence) {
        flush();
        const code = [];
        i++;
        while (i < lines.length && !lines[i].match(new RegExp("^\\s*" + fence[1] + "\\s*$"))) code.push(lines[i++]);
        i++;
        out += '<div class="code"><div class="code-head"><span>' + (fence[2] || "code") +
          '</span><button class="copy-code" type="button">Copy</button></div><pre><code>' + code.join("\n") + "</code></pre></div>";
        continue;
      }
      let m;
      if (math && (m = l.match(/^\s*(\$\$|\\\[)(.*)$/))) {
        const closeTok = m[1] === "$$" ? "$$" : "\\]";
        const rest = m[2];
        const closeIdx = rest.indexOf(closeTok);
        if (closeIdx < 0) {
          flush();
          const texLines = [];
          if (rest.trim()) texLines.push(rest);
          i++;
          while (i < lines.length) {
            const cur = lines[i];
            const endIdx = cur.indexOf(closeTok);
            if (endIdx >= 0 && !isEscaped(cur, endIdx)) {
              const before = cur.slice(0, endIdx);
              if (before.trim()) texLines.push(before);
              const after = cur.slice(endIdx + closeTok.length);
              i++;
              out += renderMath(texLines.join("\n"), true);
              if (after.trim()) para.push(after.trimStart());
              break;
            }
            texLines.push(cur);
            i++;
            if (i >= lines.length) out += renderMath(texLines.join("\n"), true);
          }
          continue;
        } else if (!isEscaped(rest, closeIdx) && !rest.slice(closeIdx + closeTok.length).trim()) {
          flush();
          out += renderMath(rest.slice(0, closeIdx), true);
          i++;
          continue;
        }
      }
      if ((m = l.match(/^(#{1,6})\s+(.*)$/))) { flush(); const n = Math.min(m[1].length + 1, 6); out += "<h" + n + ">" + inline(m[2], opts) + "</h" + n + ">"; i++; continue; }
      if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(l)) { flush(); out += "<hr>"; i++; continue; }
      if (/^\s*\|.*\|\s*$/.test(l) && i + 1 < lines.length && /^\s*\|?\s*:?-{2,}/.test(lines[i + 1])) {
        flush();
        const rows = [];
        while (i < lines.length && /^\s*\|.*\|\s*$/.test(lines[i])) rows.push(lines[i++]);
        out += table(rows, opts);
        continue;
      }
      if (/^\s*&gt;\s?/.test(l)) {
        flush();
        const q = [];
        while (i < lines.length && /^\s*&gt;\s?/.test(lines[i])) q.push(lines[i++].replace(/^\s*&gt;\s?/, ""));
        out += "<blockquote>" + render.raw(q.join("\n"), opts) + "</blockquote>";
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
        out += (ordered ? "<ol>" : "<ul>") + items.map((t) => "<li>" + inline(t, opts).replace(/\n/g, "<br>") + "</li>").join("") + (ordered ? "</ol>" : "</ul>");
        continue;
      }
      if (/^\s*$/.test(l)) { flush(); i++; continue; }
      para.push(l);
      i++;
    }
    flush();
    return out;
  }
  // blockquote content is already escaped: render it without escaping again
  render.raw = function (escaped, opts) {
    return render(unesc(escaped), opts);
  };
  window.QEMarkdown = { render: render, escape: esc };
})();
