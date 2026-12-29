"""Browser check of the panel's chat while a reply is written (headless, Playwright for Python): scrolling, the Thinking
block, formulas, and that no reply gets HTML, a script or a request to another host into the page. The panel's own pages and its
content security policy are the real ones; the model server is a stream inside the page that the check feeds piece by piece.

Usage: python3 chat_check.py --python PY [--panel qengine_panel.py] [--out DIR] [--browser firefox] [--only scroll,math,safety,size,narrow]
  (run it with an interpreter that has playwright; --python runs the panel and needs huggingface_hub)
"""
import argparse
import os
import shutil
import sys
import tempfile

from playwright.sync_api import sync_playwright

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_panel as tp  # noqa: E402

check = tp.check

MOCK = """
(() => {
  const real = window.fetch.bind(window), enc = new TextEncoder();
  const json = (x) => Promise.resolve(new Response(JSON.stringify(x), {headers: {"Content-Type": "application/json"}}));
  const server = {up: true, running: [{model: "m", state: "ready"}], load: {}};
  window.fetch = (u, o) => {
    if (u === "/api/chat/models") return json({models: [{id: "m", label: "Model", name: "Model"}], server});
    if (u === "/api/server") return json(server);
    if (u === "/v1/chat/completions") {
      window.asked = JSON.parse(o.body);
      return Promise.resolve(new Response(new ReadableStream({start(c) { window.out = c; }})));
    }
    return real(u, o);
  };
  const put = (x) => window.out.enqueue(enc.encode("data: " + JSON.stringify(x) + "\\n\\n"));
  window.say = (d) => put({choices: [{delta: d}]});
  window.end = () => { put({choices: [], usage: {prompt_tokens: 3, completion_tokens: 5}}); window.out.close(); };
  window.ran = [];
  for (const f of ["alert", "confirm", "prompt"]) window[f] = (...a) => { window.ran.push([f, ...a]); return true; };
})();
"""


class Chat:
    def __init__(self, browser, port, width=1100, height=700):
        self.ctx = browser.new_context(viewport={"width": width, "height": height})
        self.page = self.ctx.new_page()
        self.errors, self.hosts, self.port = [], set(), port
        self.page.on("pageerror", lambda e: self.errors.append(str(e)))
        self.page.on("console", lambda m: self.errors.append(m.text) if m.type == "error" else None)
        self.page.on("request", lambda r: self.hosts.add(r.url.split("/")[2] if "//" in r.url else r.url[:20]))
        self.page.add_init_script(MOCK)
        self.page.goto("http://127.0.0.1:%d/#chat" % port)
        self.page.wait_for_selector("#c-model option", state="attached")
        self.frames()

    def js(self, code, arg=None):
        return self.page.evaluate(code, arg)

    def frames(self, n=3):
        self.js("async (n) => { for (let i = 0; i < n; i++) await new Promise((r) => requestAnimationFrame(r)); }", n)

    def ask(self, text="hello"):
        self.js("() => { window.out = null; }")
        self.page.fill("#c-input", text)
        self.page.press("#c-input", "Enter")
        for _ in range(100):
            if self.js("() => !!window.out"):
                return self.frames()
            self.page.wait_for_timeout(20)
        raise RuntimeError("no request came")

    def say(self, n=1, **delta):
        for _ in range(n):
            self.js("(d) => window.say(d)", delta)
            self.frames(2)

    def end(self):
        self.js("() => window.end()")
        for _ in range(100):
            if self.js("() => !document.querySelector('#c-send').classList.contains('hidden')"):
                return self.frames()
            self.page.wait_for_timeout(20)
        raise RuntimeError("the reply did not end")

    def pos(self):
        """(the scroll position, how far the end is)"""
        return self.js("() => { const b = document.querySelector('#c-msgs'); return [b.scrollTop, b.scrollHeight - b.scrollTop - b.clientHeight]; }")

    def wheel(self, dy):
        b = self.page.locator("#c-msgs").bounding_box()
        self.page.mouse.move(b["x"] + b["width"] / 2, b["y"] + b["height"] / 2)
        left, before = dy, None
        while left and before != self.pos()[0]:          # (Firefox goes at most a page with one turn, and in small steps)
            before = self.pos()[0]
            step = max(-400, min(400, left))
            left -= step
            self.page.mouse.wheel(0, step)
            self.page.wait_for_timeout(120)
        self.frames()

    def last(self, sel):
        return self.page.locator(".msg.assistant").last.locator(sel)

    def render(self, text):
        return self.js("(t) => window.QEMarkdown.render(t, {math: true})", text)

    def close(self):
        self.ctx.close()


LINE = "One more line of the reply, long enough to be read. \n\n"


def scroll(b, port, out):
    c = Chat(b, port)
    c.ask()
    c.say(60, reasoning_content="A thought. \n")
    check(c.pos()[1] <= 2, "Thinking is written: the chat follows its end")
    c.js("() => { window.node = document.querySelector('details.think summary'); }")
    box = c.last("details.think summary").bounding_box()
    c.wheel(-400)
    at = c.pos()[0]
    c.say(20, reasoning_content="A thought. \n")
    check(abs(c.pos()[0] - at) <= 1, "scrolled up while it writes: the place stays (%s, %s)" % (at, c.pos()[0]))
    c.wheel(5000)
    c.say(5, reasoning_content="A thought. \n")
    check(c.pos()[1] <= 2, "scrolled to the end again: the chat follows again")
    c.wheel(-9000)
    box = c.last("details.think summary").bounding_box()
    c.page.mouse.move(box["x"] + 20, box["y"] + box["height"] / 2)
    c.page.mouse.down()
    c.say(3, reasoning_content="A thought. \n")
    c.page.mouse.up()
    c.frames()
    c.say(3, reasoning_content="A thought. \n")
    check(c.js("() => window.node === document.querySelector('details.think summary') && !document.querySelector('details.think').open"),
          "a click on Thinking counts although text came between press and release, and it stays closed")
    c.say(content="The answer. ")
    c.last("details.think summary").click()
    c.say(3, content=LINE)
    check(c.js("() => document.querySelector('details.think').open"), "opened while the answer is written: it stays open")
    c.say(content="")
    c.end()
    check(c.js("() => document.querySelector('details.think').open"), "and at the end of the reply")
    kept = c.js("() => JSON.parse(localStorage.getItem('qe.chats.v1'))[0].messages[1]")
    check(kept["content"].startswith("The answer. ") and not kept.get("thinkingActive") and not kept.get("thinkingAutoClose"),
          "the stored reply is complete, with nothing left to be closed later")
    c.close()

    c = Chat(b, port)                                    # closing Thinking at the end of the chat: the answer is followed
    c.ask()
    c.say(60, reasoning_content="A thought. \n")
    c.js("() => document.querySelector('details.think summary').click()")
    c.frames(5)
    c.say(60, content=LINE)
    check(c.pos()[1] <= 2, "Thinking closed by hand at the end of the chat: the answer is followed (%s from the end)" % c.pos()[1])
    c.end()
    c.close()

    c = Chat(b, port)                                    # nothing to scroll yet
    c.ask()
    c.say(content="Short. ")
    c.wheel(-200)
    c.say(60, content=LINE)
    check(c.pos()[1] <= 2, "the wheel turned up while there is nothing to scroll: the reply is followed (%s from the end)" % c.pos()[1])
    c.js("() => document.querySelector('#c-msgs').dispatchEvent(new WheelEvent('wheel', {deltaY: -100, ctrlKey: true}))")
    c.say(5, content=LINE)
    check(c.pos()[1] <= 2, "zoomed in with Ctrl and the wheel: the reply is followed (%s from the end)" % c.pos()[1])
    c.js("() => { const p = document.querySelector('.msg.assistant .ans p'); getSelection().selectAllChildren(p); window.first = p; }")
    c.say(5, content=LINE)
    check(c.js("() => window.first === document.querySelector('.msg.assistant .ans p') && getSelection().toString().includes('Short.')"),
          "text selected in the written part of the answer stays selected")
    c.js("() => { location.hash = '#settings'; }")
    c.page.wait_for_selector("#f-dir")
    c.say(content="Written while another page is open.")
    c.js("() => { location.hash = '#chat'; }")
    c.page.wait_for_selector(".msg.assistant")
    c.frames(5)
    c.say(content=" And more.")
    txt = c.last(".body").inner_text()
    check("another page is open. And more." in txt, "another page and back while it writes: the reply is there and goes on (%r)" % txt[-40:])
    check(c.js("() => !document.querySelector('#c-stop').classList.contains('hidden')"), "and Stop is there")
    c.end()
    kept = c.js("() => JSON.parse(localStorage.getItem('qe.chats.v1'))[0].messages[1].content")
    check(kept.endswith("And more."), "and it is stored (%r)" % kept[-20:])
    check(not c.errors, "no script error %s" % c.errors[:3])
    c.close()


# (what, text, how many formulas, a text that must be / must not be in what is shown)
MATH = [
    ("$...$", "so $x_i + y_j$ and $a_1$", 2, None, "$"),
    ("\\(...\\)", "so \\(x_i\\) and \\(y_i\\)", 2, None, "\\("),
    ("$$ on lines of their own", "Now\n\n$$\nx = \\frac{a}{b}\n$$\n\nso", 1, "so", "$$"),
    ("\\[ on lines of their own", "Now\n\\[\nx = 1\n\\]\nso", 1, "so", "\\["),
    ("empty lines inside $$", "$$\n\nx = 1\n\n$$\nafter", 1, "after", "$$"),
    ("a formula of several lines in a paragraph", "text $$a\n+ b$$ after", 1, "after", "$$"),
    ("a formula of several lines in a list", "- item\n  $$\n  a_1\n  + b_1\n  $$\n- next", 1, "next", "$$"),
    ("aligned, with & and <", "$$\\begin{aligned} a &< b \\\\ c &> d \\end{aligned}$$", 1, None, "aligned"),
    ("in a table, a heading, a quote and bold", "# $h$\n\n| a | b |\n|---|---|\n| $c$ | d |\n\n> $q$\n\n**$b$**", 4, None, "$"),
    ("prices", "it costs $5 and $10, or $5-$10, or 5$ + 10$", 0, "it costs $5 and $10, or $5-$10, or 5$ + 10$", None),
    ("an escaped dollar", "it costs \\$5 or \\$6", 0, "it costs $5 or $6", None),
    ("paths of a shell", "copy $HOME/$USER to $PREFIX/$NAME", 0, "copy $HOME/$USER to $PREFIX/$NAME", None),
    ("the number of a process", "$$ is the number of the shell\n\nA *second* paragraph\n\n```\ncode\n```", 0, "$$ is the number of the shell", None),
    ("code", "`$x$` and\n```\n$$y$$\n```", 0, "$$y$$", None),
    ("a link with dollars", "[list](https://example.com/?$filter=a&$top=5) and $x$", 1, "list", "filter"),
    ("a link with a formula as its text", "[$x$](https://example.com/a_b_c)", 1, None, None),
    ("a formula between two backticks, the first one escaped", "\\` $x$ ` end", 0, "$x$", "\u0000"),
    ("a formula with a macro of its own", "$\\def\\half{\\frac{1}{2}} \\half + \\half$", 1, None, "$"),
    ("a mistake in a formula", "so $\\frac{a}$ is wrong", 0, "\\frac{a}", None),
]


def text_of(c, src):
    """[formulas, the text shown, tags of MathML with HTML in them, elements in the attribute of a link]"""
    return c.js("""(t) => { const d = document.createElement('div'); d.innerHTML = window.QEMarkdown.render(t, {math: true});
      const n = d.querySelectorAll('.katex').length, br = d.querySelectorAll('.katex br, math br').length;
      const href = [...d.querySelectorAll('a')].map((a) => a.getAttribute('href'));
      const raw = [...d.querySelectorAll('annotation')].map((a) => a.textContent).join(' ');
      d.querySelectorAll('.katex-mathml').forEach((e) => e.remove());
      return [n, d.textContent, br, href, raw]; }""", src)


def math(b, port, out):
    c = Chat(b, port)
    for what, src, n, there, gone in MATH:
        got, txt, br, href, raw = text_of(c, src)
        ok = got == n and not br and (there is None or there in txt) and (gone is None or gone not in txt)
        ok = ok and all(h in ("https://example.com/?$filter=a&$top=5", "https://example.com/a_b_c") for h in href)
        check(ok, "%s: %d formula(s)%s" % (what, n, "" if ok else ": got %d, shown %r, %d br, links %s" % (got, txt[:120], br, href)))
    check(c.js("() => !window.QEMarkdown.render('$x$').includes('katex')"), "without { math: true } nothing is a formula (update notes)")
    # a formula that is still being written shows as text, in one piece, and never as an error
    whole = "Then\n\n$$\n\\frac{a_1}{b_1} + c_2\n$$\n\ndone $y_1$ and \\(z_1\\)."
    bad = []
    for i in range(1, len(whole) + 1):
        h = c.render(whole[:i])
        if "katex-error" in h or "<em>" in h:
            bad.append(whole[:i][-12:])
        if 8 < i < 30 and "frac"[:max(0, i - 10)] not in h:
            bad.append("gone: " + repr(whole[:i][-12:]))
    check(not bad, "every beginning of a reply with formulas: no error and nothing vanishes (%d of %d wrong %s)" % (len(bad), len(whole), bad[:2]))
    c.ask()
    c.say(content="The roots are\n\n$$\nx_{1,2} = \\frac{-b \\pm \\sqrt{b^2 - 4ac}}{2a}\n$$\n\nwith $a \\ne 0$, for $5 or $10.\n\n"
                  "- a sum $\\sum_{i=1}^{n} i = \\frac{n(n+1)}{2}$\n- `$code$`\n")
    c.end()
    c.page.wait_for_timeout(200)
    check(c.js("() => document.fonts.check('16px KaTeX_Main') && [...document.fonts].some((f) => f.family.includes('KaTeX') && f.status === 'loaded')"),
          "the fonts of KaTeX load from the panel")
    if out:
        c.page.screenshot(path=os.path.join(out, "chat-formulas.png"))
    check(not c.errors, "no script error %s" % c.errors[:3])
    c.close()


EVIL = [
    "$\\href{javascript:alert(1)}{x}$", "$\\url{javascript:alert(1)}$", "$\\includegraphics{https://example.net/a.png}$",
    "$\\htmlClass{composer}{x}$ $\\htmlId{c-send}{x}$ $\\htmlStyle{position:fixed;inset:0}{x}$ $\\htmlData{x=1}{y}$",
    "$<img src=x onerror=alert(1)>$", "$$<script>alert(1)</script>$$", "$\\text{<img src=x onerror=alert(1)>}$",
    "$\\text{</annotation></semantics></math><img src=x onerror=alert(1)>}$", "$$\n</annotation><img src=x onerror=alert(1)>\n$$",
    "$\\bad{\" onmouseover=\"alert(1)}$", "$\\color{red\" onmouseover=\"alert(1)}{x}$", "$\\textcolor{url(https://example.net/x)}{x}$",
    "[x](https://example.com/$a$)", "[x](https://example.com/`a`onmouseover=alert(1))", "[x](https://example.com/$\\bad\"onmouseover=alert(1)//$)",
    "[$x$](javascript:alert(1))", "[$\"onmouseover=alert(1)$](https://example.com/)",
    "\u00000\u0000 $x$ \u00000\u0000 [y](https://example.com/\u00000\u0000)", "`<img src=x onerror=alert(1)>` $x$",
    "$\\def\\a{\\href{javascript:alert(1)}{x}}\\a$", "| $<img src=x onerror=alert(1)>$ | b |\n|---|---|\n| $x$ | `$<b>$` |",
    "> $$\n> <img src=x onerror=alert(1)>\n> $$", "$\\unicode{x3c}img src=x onerror=alert(1)\\unicode{x3e}$",
]


def safety(b, port, out):
    c = Chat(b, port)
    c.ask()
    for e in EVIL:
        c.say(content=e + "\n\n")
    c.end()
    found = c.js("""() => { const bad = [];
      for (const e of document.querySelectorAll('.msg.assistant .ans *')) {
        if (['IMG', 'SCRIPT', 'IFRAME', 'OBJECT', 'EMBED', 'LINK', 'STYLE', 'FORM', 'INPUT', 'BASE', 'META'].includes(e.tagName.toUpperCase())) bad.push(e.outerHTML.slice(0, 80));
        for (const a of e.attributes) {
          if (/^on/i.test(a.name) || a.name === 'id' || a.name.startsWith('data-')) bad.push(e.tagName + ' ' + a.name);
          if (['href', 'src', 'xlink:href'].includes(a.name) && !/^https?:/.test(a.value)) bad.push(a.name + '=' + a.value.slice(0, 60));
          if (a.name === 'href' && /[<> ]/.test(a.value)) bad.push('broken link ' + a.value.slice(0, 60));
          if (a.name === 'style' && /url|position:\\s*fixed/i.test(a.value)) bad.push('style ' + a.value.slice(0, 60)); }
        if (e.classList.contains('composer')) bad.push('class composer'); }
      return bad; }""")
    check(not found, "%d attempts to get HTML, a script or a style in: none did %s" % (len(EVIL), found[:5]))
    for a in c.page.locator(".msg.assistant .ans a").all()[:20]:
        a.hover(force=True)
    check(c.js("() => window.ran.length") == 0, "no script of a reply ran")
    check(c.hosts == {"127.0.0.1:%d" % port}, "every request went to the panel (%s)" % sorted(c.hosts))
    csp = tp.urllib.request.urlopen("http://127.0.0.1:%d/" % port).headers["Content-Security-Policy"]
    check(csp == "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'",
          "the content security policy is as before")
    check(not [e for e in c.errors if "Content Security" in e], "and nothing had to be blocked by it %s" % c.errors[:2])
    c.close()


SIZE = [
    ("a rule of 100000 em", "$\\rule{100000em}{100000em}$"), ("a box raised by -100000 em", "$\\raisebox{-100000em}{x}$"),
    ("a line break of 100000 em", "$$a\\\\[100000em]b$$"), ("space of 100000 em", "$a\\hspace{100000em}b$ $$a\\kern-100000em b$$"),
    ("macros that double", "$\\def\\a{xx}" + "".join("\\def\\%s{\\%s\\%s}" % (chr(98 + i), chr(97 + i), chr(97 + i)) for i in range(20)) + "\\u$"),
    ("a long macro used 499 times", "$\\def\\a{" + "x" * 2000 + "}" + "\\a" * 499 + "$"), ("50,000 open brackets", "[" * 50000),
    ("a macro that calls itself", "$\\def\\a{\\a\\a}\\a$"), ("100,000 open braces", "$" + "{" * 100000 + "$"),
    ("a formula of 200,000 characters", "$$" + "x+" * 100000 + "$$"), ("50,000 single dollars", "$a " * 50000),
    ("50,000 openings", "\\(a " * 50000), ("200,000 backslashes", "\\" * 200000), ("20,000 lines of $$ without an end", "$$ a\n\n" * 20000 + "$$"),
]


def size(b, port, out):
    c = Chat(b, port)
    for what, src in SIZE:
        ms, w, h, n = c.js("""(t) => { const d = document.createElement('div'); d.className = 'msg'; d.style.width = '800px';
          const b = document.createElement('div'); b.className = 'body'; d.appendChild(b);
          const t0 = performance.now(); b.innerHTML = window.QEMarkdown.render(t, {math: true}); const ms = performance.now() - t0;
          document.querySelector('#c-msgs').replaceChildren(d);
          const r = [ms, d.scrollWidth, d.scrollHeight, b.querySelectorAll('*').length]; return r; }""", src)
        lines = src.count("\n") + len(src) / 60
        ok = ms < 700 and h < 3000 + 60 * lines
        check(ok, "%s: %.0f ms, %d x %d pixels, %d nodes" % (what, ms, w, h, n))
    many = "\n\n".join("Line %d: $x_{%d} = \\frac{a_{%d}}{\\sqrt{b + %d}}$ and\n$$\\sum_{i=1}^{%d} i^2$$" % ((i,) * 5) for i in range(150))
    first, again = c.js("""(t) => { const r = []; for (const x of ['', ' more']) { const t0 = performance.now(); window.QEMarkdown.render(t + x, {math: true});
      r.push(performance.now() - t0); } return r; }""", many)
    check(again < 16, "300 formulas: the first time %.0f ms, with the next piece of the reply %.1f ms" % (first, again))
    first, again = c.js("""() => { let t = ''; for (let i = 0; i < 1500; i++) t += 'value $y_{' + i + '}$ and\\n'; const r = []; for (const x of ['', ' more']) {
      const t0 = performance.now(); window.QEMarkdown.render(t + x, {math: true}); r.push(performance.now() - t0); } return r; }""")
    check(again < 40, "1,500 formulas: the first time %.0f ms, with the next piece %.1f ms: none is made again" % (first, again))
    c.close()
    c = Chat(b, port)
    c.ask()
    c.say(content=many + "\n\n")
    ms = c.js("""async () => { const r = []; for (let i = 0; i < 20; i++) { const t0 = performance.now(); window.say({content: 'word '});
      await new Promise((f) => requestAnimationFrame(f)); await new Promise((f) => requestAnimationFrame(f)); document.body.offsetHeight; r.push(performance.now() - t0); }
      return r.sort((x, y) => x - y)[10]; }""")
    check(ms < 120, "each further piece of that reply is on the screen after %.0f ms (median of 20)" % ms)
    c.end()
    c.close()


def narrow(b, port, out):
    c = Chat(b, port, 390, 780)
    c.ask()
    c.say(content="Wide:\n\n$$\n" + " + ".join("x_{%d}^{2}" % i for i in range(40)) + "\n$$\n\nand inline $" + " + ".join("y_{%d}" % i for i in range(40)) + "$ end.\n")
    c.end()
    w = c.js("() => { const b = document.querySelector('#c-msgs'), k = document.querySelector('.katex-display'); return [document.documentElement.scrollWidth, innerWidth, b.scrollWidth, b.clientWidth, k.scrollWidth > k.clientWidth]; }")
    check(w[0] <= w[1] and w[3] <= w[1], "390 pixels: page and chat are not wider than the screen (%s)" % w)
    check(w[2] <= w[3] and w[4], "a wide formula scrolls by itself, the chat does not (%s)" % w)
    if out:
        c.page.screenshot(path=os.path.join(out, "chat-narrow.png"))
    c.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--panel", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--browser", default="chromium")
    ap.add_argument("--only", default="scroll,math,safety,size,narrow")
    a = ap.parse_args()
    if a.panel:
        tp.PANEL = os.path.abspath(a.panel)
    if a.out:
        os.makedirs(a.out, exist_ok=True)
    work = tempfile.mkdtemp(prefix="qe-chat-check-")
    os.makedirs(os.path.join(work, "root"))
    p = tp.Panel(a.python, work, "chat", probe="win_3x3090")
    try:
        check(p.start({"modelsDir": os.path.join(work, "models"), "updateChecks": False}), "panel starts")
        with sync_playwright() as pw:
            b = getattr(pw, a.browser).launch(headless=True)
            for name in a.only.split(","):
                print("== " + name)
                try:
                    globals()[name](b, p.port, a.out)
                except Exception as e:
                    check(False, "%s stopped: %s" % (name, str(e).splitlines()[0]))
            b.close()
    finally:
        p.stop()
        shutil.rmtree(work, ignore_errors=True)
    n = sum(1 for r, _ in tp.results if r)
    print("%d of %d passed" % (n, len(tp.results)))
    return 0 if n == len(tp.results) else 1


if __name__ == "__main__":
    sys.exit(main())
