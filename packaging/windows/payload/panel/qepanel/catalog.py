"""Plain-language machine checks and which models this machine can run (from models.json and the hardware facts)."""
import os
import re

from . import hw
from .util import IS_WIN, PANEL_DIR, read_json

SUPPORTED_TEXT = "an NVIDIA RTX 30, 40 or 50 series card"
RAM_SLACK = 1.5     # a "32 GB" machine reports 31.7-31.9 GB


def load_catalog():
    path = os.environ.get("QE_PANEL_CATALOG")
    if not path:
        path = os.path.join(PANEL_DIR, "models.json")
        if not os.path.exists(path):    # (run from the source tree)
            path = os.path.join(os.path.dirname(os.path.abspath(hw.__file__)), "models.json")
    cat = read_json(path, None)
    if not cat or "models" not in cat:
        raise RuntimeError("model list not readable: %s" % path)
    return cat


# ---------------------------------------------------------------- graphics cards
def _cc_from_name(name):
    n = name.upper()
    rules = [
        (r"RTX\s*PRO\s*\d+.*BLACKWELL|RTX\s*50\d\d|B\d{3,}\b.*RTX", "12.0"),
        (r"RTX\s*40\d\d|RTX\s*\d000\s*ADA|\bL40|\bL4\b", "8.9"),
        (r"RTX\s*30\d\d|RTX\s*A\d{3,4}\b|\bA40\b|\bA10G?\b|\bA16\b|\bA2\b", "8.6"),
        (r"\bA100\b|\bA30\b", "8.0"),
        (r"\bH100\b|\bH200\b|\bGH200\b", "9.0"),
        (r"\bB200\b|\bGB200\b|\bB100\b", "10.0"),
        (r"RTX\s*20\d\d|TITAN\s*RTX|QUADRO\s*RTX|GTX\s*16\d\d|\bT4\b|\bT\d{3,4}\b", "7.5"),
        (r"TITAN\s*V|\bV100\b", "7.0"),
        (r"GTX\s*10\d\d|TITAN\s*XP?\b|\bP\d{3,4}\b|\bP40\b|\bP100\b|MX\d{3}", "6.1"),
        (r"GTX\s*9\d\d|GTX\s*7\d\d|\bM\d{3,4}\b", "5.2"),
    ]
    for pat, cc in rules:
        if re.search(pat, n):
            return cc
    return None


def nvidia_card_support(name, cc):
    """(supported: True / False / None for unknown, compute capability, reason when not supported)."""
    cc = cc or _cc_from_name(name)
    if not cc:
        return None, None, ""
    major, minor = (int(x) for x in cc.split(".")[:2])
    if (major == 8 and minor >= 6) or major == 12:
        return True, cc, ""
    if major < 8:
        return False, cc, ("%s is older than the RTX 30 series (compute capability %s). QEngine needs %s."
                           % (name, cc, SUPPORTED_TEXT))
    return False, cc, ("%s (compute capability %s) is not covered: this package is built for RTX 30, 40 and 50 series "
                       "cards (compute capability 8.6, 8.9 and 12.x)." % (name, cc))


def _vendor(adapter):
    s = ("%s %s" % (adapter.get("maker", ""), adapter.get("name", ""))).upper()
    if "NVIDIA" in s:
        return "nvidia"
    if "AMD" in s or "RADEON" in s or "ADVANCED MICRO" in s or "ATI " in s:
        return "amd"
    if "INTEL" in s:
        return "intel"
    if "MICROSOFT" in s or "HYPER-V" in s or "BASIC DISPLAY" in s or "REMOTE" in s or "VMWARE" in s or "VIRTUAL" in s:
        return "virtual"
    return "other"


def cards(facts, settings):
    """Supported NVIDIA cards and the card plan, as the launcher computes it (launcher/qengine.ps1 Get-CardPlan)."""
    gpus = []
    for g in facts["nvidia"].get("gpus", []):
        ok, cc, why = nvidia_card_support(g["name"], g.get("cc"))
        gpus.append(dict(g, supported=ok, cc=cc, why=why))
    usable = [g for g in gpus if g["supported"] is not False]
    explicit = str(settings.get("gpus") or "").strip()
    note = ""
    if explicit:
        ids = [int(x) for x in re.findall(r"\d+", explicit)]
        by_id = {g["id"]: g for g in gpus}
        base = [by_id[i] for i in ids if i in by_id]     # in the order given, as the launcher (its first = 1-card GPU)
        three = four = base
        note = "Cards chosen in Settings: %s" % ", ".join(str(i) for i in ids)
    else:
        base = [g for g in usable if not g["display"]]
        three = four = base
        if not base and usable:
            base = list(usable)      # every card drives a display: it is shared with the desktop
            three = four = base
            note = "Your card also drives your screen; Windows keeps about 1-2 GB of it for the desktop."
        elif settings.get("allowDisplayCard"):
            three = usable[:3] if len(base) < 3 else base
            four = usable[:4] if len(base) < 4 else base
    return {"all": gpus, "usable": usable, "base": base, "three": three, "four": four, "note": note}


def checks(facts, settings, catalog):
    """The 'This computer' page: a list of {id, status ok|warn|fail|info, title, detail, fix}."""
    res = []
    drv_fix = {"label": "Download the NVIDIA driver", "url": catalog.get("driverUrl")}
    hw_fix = {"label": "Which cards QEngine supports", "url": catalog.get("hardwareUrl")}
    nv = facts["nvidia"]
    plan = cards(facts, settings)
    adapters = facts.get("adapters") or []
    others = [a for a in adapters if _vendor(a) in ("amd", "intel", "other")]
    nv_adapters = [a for a in adapters if _vendor(a) == "nvidia"]

    # graphics cards
    if not nv.get("smi"):
        if nv_adapters:
            res.append({"id": "gpu", "status": "fail", "title": "NVIDIA driver not installed",
                        "detail": "Windows sees %s, but the NVIDIA driver (nvidia-smi) is missing. Install the current "
                                  "NVIDIA driver, then reopen this page." % ", ".join(a["name"] for a in nv_adapters),
                        "fix": drv_fix})
        else:
            found = ", ".join(a["name"] for a in adapters) or "no graphics card could be read"
            res.append({"id": "gpu", "status": "fail", "title": "No supported graphics card",
                        "detail": "This computer has: %s. QEngine needs %s; AMD and Intel graphics (including "
                                  "graphics built into the processor) are not supported." % (found, SUPPORTED_TEXT),
                        "fix": hw_fix})
    elif not plan["all"]:
        res.append({"id": "gpu", "status": "fail", "title": "No NVIDIA card found",
                    "detail": "The NVIDIA driver is installed but lists no card%s." % (
                        nv.get("error") and " (%s)" % nv["error"] or ""), "fix": drv_fix})
    elif not plan["usable"]:
        res.append({"id": "gpu", "status": "fail", "title": "This graphics card is not supported",
                    "detail": " ".join(g["why"] for g in plan["all"]), "fix": hw_fix})
    else:
        names = {}
        for g in plan["usable"]:
            key = "%s (%g GB)" % (g["name"], g["vramGB"])
            names[key] = names.get(key, 0) + 1
        txt = ", ".join(("%d x %s" % (n, k)) if n > 1 else k for k, n in names.items())
        unknown = [g for g in plan["usable"] if g["supported"] is None]
        res.append({"id": "gpu", "status": "warn" if unknown else "ok",
                    "title": "%d supported NVIDIA card%s" % (len(plan["usable"]), "s" if len(plan["usable"]) > 1 else ""),
                    "detail": txt + (". %s could not be identified; it may not work." % ", ".join(g["name"] for g in unknown)
                                     if unknown else "") + (" " + plan["note"] if plan["note"] else ""),
                    "fix": None})
        bad = [g for g in plan["all"] if g["supported"] is False]
        if bad:
            res.append({"id": "gpu-unsupported", "status": "warn", "title": "Some NVIDIA cards are not used",
                        "detail": " ".join(g["why"] for g in bad) + " QEngine uses only the supported cards; if a "
                                  "model fails to start, pick the cards in Settings.", "fix": hw_fix})
    if others and nv.get("smi") and plan["usable"]:
        res.append({"id": "gpu-other", "status": "info", "title": "Other graphics not used",
                    "detail": "%s: not used by QEngine (it runs only on NVIDIA cards). Nothing to do."
                              % ", ".join(a["name"] for a in others), "fix": None})

    # driver
    if nv.get("smi") and plan["all"]:
        cuda, need = nv.get("cuda"), catalog.get("minCuda", "13.1")
        drv = nv.get("driver") or "?"
        if not cuda:
            res.append({"id": "driver", "status": "warn", "title": "Driver version unknown",
                        "detail": "Driver %s: its CUDA version could not be read. QEngine needs a driver for CUDA %s "
                                  "or newer." % (drv, need), "fix": drv_fix})
        elif _ver(cuda) < _ver(need):
            res.append({"id": "driver", "status": "fail", "title": "NVIDIA driver too old",
                        "detail": "Your driver (%s) supports CUDA %s; QEngine needs CUDA %s or newer. Install the "
                                  "current NVIDIA driver (nothing else: the CUDA runtime comes with QEngine)."
                                  % (drv, cuda, need), "fix": drv_fix})
        else:
            res.append({"id": "driver", "status": "ok", "title": "NVIDIA driver is new enough",
                        "detail": "Driver %s (CUDA %s)." % (drv, cuda), "fix": None})

    # HAGS (Windows): matters for 2 cards
    if facts.get("os") == "windows" and plan["usable"]:
        h = facts.get("hags")
        fix = {"label": "Open graphics settings", "url": "ms-settings:display-advancedgraphics"}
        if h == 2:
            res.append({"id": "hags", "status": "ok", "title": "Hardware-accelerated GPU scheduling is on",
                        "detail": "", "fix": None})
        else:
            many = len(plan["base"]) >= 2
            res.append({"id": "hags", "status": "warn" if many else "info",
                        "title": "Hardware-accelerated GPU scheduling is off" if h is not None else
                                 "Hardware-accelerated GPU scheduling: unknown",
                        "detail": "With 2 or more cards, long prompts are about 35 % slower without it. Turn it on in "
                                  "Settings > System > Display > Graphics > Default graphics settings, then restart "
                                  "the computer." if many else
                                  "Only matters with 2 or more cards. You can turn it on in Settings > System > Display "
                                  "> Graphics.", "fix": fix})

    # RAM
    ram = facts.get("ramGB")
    if ram:
        status = "ok" if ram + RAM_SLACK >= 64 else ("warn" if ram + RAM_SLACK >= 32 else "fail")
        res.append({"id": "ram", "status": status, "title": "%g GB of RAM" % ram,
                    "detail": {"ok": "Enough for the 1- and 2-card models; Qwen3.8-Flash-Next wants 128 GB for its "
                                     "full defaults." if ram + RAM_SLACK < 128 else "Enough for every Windows model.",
                               "warn": "Enough for the 1-card models; more RAM (64 GB or more) lets more models run.",
                               "fail": "Less than 32 GB: the models here need 32 GB of RAM or more."}[status],
                    "fix": None})

    # disk
    mdir = settings.get("modelsDir") or ""
    free = hw.free_gb_at(mdir) if mdir else None
    smallest = min((m["sizeGB"] for m in catalog["models"] if m.get("windows") and m.get("sizeGB")), default=0)
    if free is not None:
        status = "ok" if free >= smallest + 2 else "warn"
        res.append({"id": "disk", "status": status, "title": "%g GB free for models" % free,
                    "detail": "Models folder: %s. %s" % (mdir, "The smallest model needs %g GB." % smallest
                                                          if status == "warn" else
                                                          "Models are 20-130 GB each; you can change the folder in "
                                                          "Settings."),
                    "fix": {"label": "Change the models folder", "url": "#settings"} if status == "warn" else None})
    return res, plan


def _ver(v):
    try:
        return tuple(int(x) for x in str(v).split(".")[:2])
    except ValueError:
        return (0, 0)


def blockers(facts, catalog):
    """Machine-wide reasons no model can run (shown on every model)."""
    nv = facts["nvidia"]
    if not nv.get("smi"):
        if any(_vendor(a) == "nvidia" for a in facts.get("adapters") or []):
            return "The NVIDIA driver is not installed."
        names = ", ".join(a["name"] for a in facts.get("adapters") or []) or "no NVIDIA card"
        return "Unsupported graphics (%s): QEngine needs %s." % (names, SUPPORTED_TEXT)
    gpus = [nvidia_card_support(g["name"], g.get("cc")) for g in nv.get("gpus", [])]
    if not gpus:
        return "No NVIDIA card found."
    if not any(ok is not False for ok, _, _ in gpus):
        return "Unsupported card: %s" % " ".join(why for _, _, why in gpus)
    cuda = nv.get("cuda")
    need = catalog.get("minCuda", "13.1")
    if cuda and _ver(cuda) < _ver(need):
        return "NVIDIA driver too old (supports CUDA %s, needs %s): update the driver." % (cuda, need)
    return ""


def _fit(setup, plan, ram, reserve):
    """List of reasons this setup does not fit (empty = fits), and the cards it would use."""
    n = setup["cards"]
    pool = plan["four"] if n >= 4 else plan["three"] if n == 3 else plan["base"]
    use = pool[:n]
    why = []
    if len(use) < n:
        if len(plan["usable"]) >= n:
            why.append("needs %d cards; one of yours drives the screen (allow it in Settings > Advanced)" % n)
        else:
            why.append("needs %d NVIDIA card%s (this computer: %d usable)" % (n, "s" if n > 1 else "", len(plan["usable"])))
        return why, use
    eff = min(g["vramGB"] - (reserve if g["display"] else 0) for g in use)
    if eff < setup["minVramGB"]:
        need = 24 if setup["minVramGB"] >= 20 else (16 if setup["minVramGB"] >= 14 else (12 if setup["minVramGB"] >= 10 else 8))
        have = min(g["vramGB"] for g in use)
        why.append("too little VRAM: needs %d GB per card, this computer has %g GB%s" % (
            need, have, " (part of it drives your screen)" if any(g["display"] for g in use) and have >= need else ""))
    if ram is not None and setup.get("minRamGB") and ram + RAM_SLACK < setup["minRamGB"]:
        why.append("too little RAM: needs %d GB, this computer has %g GB" % (setup["minRamGB"], ram))
    return why, use


def _speed_text(setup):
    d = setup.get("decode")
    if not d:
        return ""
    s = ("about %d tok/s" % d[0]) if d[0] == d[1] else ("%d-%d tok/s" % (d[0], d[1]))
    return s


def evaluate(facts, settings, catalog, states):
    """One entry per model: can it run here, with which setup, at what speed, why not; its download state."""
    _, plan = checks(facts, settings, catalog)
    block = blockers(facts, catalog)
    ram = facts.get("ramGB")
    reserve = float(catalog.get("displayCardReserveGB", 1.5))
    mdir = settings.get("modelsDir") or ""
    free = hw.free_gb_at(mdir) if mdir else None
    cardnames = sorted({g["name"] for g in plan["usable"]})
    out = []
    for m in catalog["models"]:
        path = (settings.get("models") or {}).get(m.get("launcherKey") or "", "")
        st = states.get(m["id"], {})
        own = st.get("folder") or os.path.join(mdir, m["folder"])
        e = {k: m.get(k) for k in ("id", "name", "variant", "summary", "hfRepo", "folder", "launcherKey", "sizeGB",
                                   "windows", "rank", "docs")}
        e.update(path=own, download=st, runnable=False, reason="", setup=None, comingSoon=None, otherSetups=[])
        key_path = path or (os.path.join(mdir, _default_folder(catalog, m["launcherKey"])) if m.get("launcherKey") else "")
        e["active"] = bool(key_path) and os.path.normcase(os.path.abspath(key_path)) == os.path.normcase(os.path.abspath(own))
        if not m.get("windows") and (IS_WIN or facts.get("os") == "windows"):
            e["reason"] = "Not in the Windows package yet (Linux only for now)."
            out.append(e)
            continue
        if block:
            e["reason"] = block
            out.append(e)
            continue
        fits, fails = [], []
        for su in m["setups"]:
            why, _ = _fit(su, plan, ram, reserve)
            if not why:
                fits.append(su)
            elif su.get("enabled", True):
                short = su["cards"] > len(plan["usable"])
                fails.append((short, len(why), su["cards"], len(fails), why))
        enabled = [su for su in fits if su.get("enabled", True)]
        soon = [su for su in fits if not su.get("enabled", True)]
        if enabled:
            # the setup with as many cards as this machine uses comes first (1-card numbers on a 1-card machine),
            # then the list order; the rest go under "Also"
            n_here = len(plan["three"]) if len(plan["three"]) >= 3 else len(plan["base"])
            # (an experimental setup never goes before one that was tested)
            enabled.sort(key=lambda x: (bool(x.get("experimental")), x["cards"] != n_here, m["setups"].index(x)))
            su = enabled[0]
            e["runnable"] = True
            e["setup"] = _setup_out(su, cardnames)
            # (setups of the same llama-swap profile are one server: the small-VRAM sizes of the 1-card profile are not
            # listed as alternatives of it or of each other)
            seen = {su.get("profile")}
            for x in enabled[1:]:
                if x.get("profile") not in seen:      # one entry per profile: its first (largest) setup that fits
                    seen.add(x.get("profile"))
                    e["otherSetups"].append(_setup_out(x, cardnames))
        else:
            # the closest setup: one with no more cards than the machine has, fewest unmet needs, fewest cards, list order
            why = min(fails)[4] if fails else ["does not fit this computer"]
            e["reason"] = why[0][0].upper() + why[0][1:] + "."
            if len(why) > 1:
                e["reason"] += " Also " + "; ".join(why[1:]) + "."
            if soon:
                su = soon[0]
                sp = _speed_text(su)
                e["comingSoon"] = "Coming soon: %s%s." % (su["label"], (" (measured %s)" % sp) if sp else
                                                         " (no measured speed yet)")
        if e["runnable"] and m.get("sizeGB") and st.get("state") not in ("done", "present"):
            need = m["sizeGB"] - st.get("doneGB", 0) + 2
            if free is not None and free < need:
                e["runnable"] = False
                e["reason"] = "Not enough disk space: needs %g GB free in %s (free: %g GB). Choose another models " \
                              "folder in Settings or free some space." % (round(need, 1), mdir, free)
                e["diskShort"] = True
        if e["runnable"] and ram is not None:
            su = next(s for s in m["setups"] if s.get("profile") == e["setup"]["profile"] and s["label"] == e["setup"]["label"])
            if su.get("recRamGB") and ram + RAM_SLACK < su["recRamGB"]:
                e["ramNote"] = "Runs, but %d GB of RAM or more is recommended (this computer: %g GB)." % (su["recRamGB"], ram)
        out.append(e)
    runnable = sorted([e for e in out if e["runnable"]], key=lambda e: e["rank"] or 99)
    rec = runnable[0]["id"] if runnable else None
    for e in out:
        e["recommended"] = e["id"] == rec
    return out, plan


def _default_folder(catalog, key):
    for m in catalog["models"]:
        if m.get("launcherKey") == key:
            return m["folder"]     # the first model of a key is the launcher's default folder
    return None


def _setup_out(su, cardnames):
    other = [c for c in cardnames if "3090" not in c]
    src = su.get("speedSource") or ""
    note = ""
    if su.get("decode") and other and "3090" in src:
        note = "Measured on RTX 3090 cards; yours (%s) may be faster or slower." % ", ".join(other)
    if su.get("note"):
        note = su["note"] + (" " + note if note else "")
    return {"label": su["label"], "cards": su["cards"], "profile": su.get("profile"), "decode": su.get("decode"),
            "prefill10k": su.get("prefill10k"), "speedSource": src, "speedText": _speed_text(su), "speedNote": note}


def profile_labels(catalog):
    """llama-swap profile -> readable label, for the chat model menu."""
    labels = {}
    for m in catalog["models"]:
        for su in m["setups"]:
            if su.get("profile") and su["profile"] not in labels:
                labels[su["profile"]] = {"model": m["name"], "launcherKey": m.get("launcherKey"), "label": su["label"]}
    return labels
