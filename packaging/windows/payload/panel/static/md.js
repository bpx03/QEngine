// Small markdown renderer for the chat (no external library): code blocks with a copy button, inline code, bold,
// italic, links, headings, lists, quotes, tables, rules. Everything is HTML-escaped first; links only http(s).
"use strict";
(function () {
  function esc(s) {
    return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  function inline(s) {
    // s is already escaped; code spans are cut out first so nothing inside them is formatted
    const codes = [];
    s = s.replace(/`([^`\n]+)`/g, (_, c) => { codes.push(c); return "\u0000" + (codes.length - 1) + "\u0000"; });
    s = s.replace(/\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)/g,
      (_, t, u) => '<a href="' + u + '" target="_blank" rel="noopener noreferrer">' + t + "</a>");
    s = s.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>").replace(/__([^_\n]+)__/g, "<strong>$1</strong>");
    s = s.replace(/(^|[^*\w])\*([^*\n]+)\*(?!\w)/g, "$1<em>$2</em>").replace(/(^|[^_\w])_([^_\n]+)_(?!\w)/g, "$1<em>$2</em>");
    s = s.replace(/~~([^~\n]+)~~/g, "<del>$1</del>");
    return s.replace(/\u0000(\d+)\u0000/g, (_, i) => "<code>" + codes[+i] + "</code>");
  }

  function table(rows) {
    const cells = (r) => r.replace(/^\s*\|/, "").replace(/\|\s*$/, "").split("|").map((c) => c.trim());
    let h = "<table><thead><tr>" + cells(rows[0]).map((c) => "<th>" + inline(c) + "</th>").join("") + "</tr></thead><tbody>";
    for (const r of rows.slice(2)) h += "<tr>" + cells(r).map((c) => "<td>" + inline(c) + "</td>").join("") + "</tr>";
    return h + "</tbody></table>";
  }

  function render(src) {
    const lines = esc(src || "").replace(/\r\n?/g, "\n").split("\n");
    let out = "", i = 0, para = [];
    const flush = () => { if (para.length) { out += "<p>" + inline(para.join("\n")).replace(/\n/g, "<br>") + "</p>"; para = []; } };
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
      if ((m = l.match(/^(#{1,6})\s+(.*)$/))) { flush(); const n = Math.min(m[1].length + 1, 6); out += "<h" + n + ">" + inline(m[2]) + "</h" + n + ">"; i++; continue; }
      if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(l)) { flush(); out += "<hr>"; i++; continue; }
      if (/^\s*\|.*\|\s*$/.test(l) && i + 1 < lines.length && /^\s*\|?\s*:?-{2,}/.test(lines[i + 1])) {
        flush();
        const rows = [];
        while (i < lines.length && /^\s*\|.*\|\s*$/.test(lines[i])) rows.push(lines[i++]);
        out += table(rows);
        continue;
      }
      if (/^\s*&gt;\s?/.test(l)) {
        flush();
        const q = [];
        while (i < lines.length && /^\s*&gt;\s?/.test(lines[i])) q.push(lines[i++].replace(/^\s*&gt;\s?/, ""));
        out += "<blockquote>" + render.raw(q.join("\n")) + "</blockquote>";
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
        out += (ordered ? "<ol>" : "<ul>") + items.map((t) => "<li>" + inline(t).replace(/\n/g, "<br>") + "</li>").join("") + (ordered ? "</ol>" : "</ul>");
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
  render.raw = function (escaped) {
    const unesc = escaped.replace(/&quot;/g, '"').replace(/&gt;/g, ">").replace(/&lt;/g, "<").replace(/&amp;/g, "&");
    return render(unesc);
  };
  window.QEMarkdown = { render: render, escape: esc };
})();
