#!/usr/bin/env bash
# probes.sh — 6 sondas de aceptacion vision-pptp contra la ventana en $API (127.0.0.1:8000).
# Uso:  [PROBE_MAXTOK=24] ./probes.sh [--pre]
#   Corre DESPUES del flip contra el engine candidato (o --pre para baseline de HOY). Solo lecturas
#   (docker logs/stats) + llamadas API normales como un cliente mas. NO toca nada del servicio.
#   --pre: modo baseline pre-flip; los fallos de P0 propios del estado pre-flip (banner != candidato,
#     '--vision ignored' presente) se registran EXPECTED-PRE-FLIP (WARN, no FAIL).
# P5 (reparada 2026-12-16): mide REUSO ESTABLE de un prefijo compartido, no "cached sube entre dos runs". El run 1
#   calienta el prefijo (imagen + texto identicos); el run 2, lanzado 1 s despues sin gap, debe reportar cached > 0 en su
#   linea [chat]. cached=0 en el run 2 solo es FAIL si en la MISMA ventana no hay marcador de desalojo; si lo hay
#   (archive lleno / evict / pool), la sonda marca P5 EVICTED (WARN): el prefijo existio y se perdio por presion, que es
#   el modo de fallo del 2026-11-20 (win-notes T1: archive-full + slot churn), NO sobre-disparo del clamp bba4230.
#   La deteccion de desalojo es por lineas del contenedor: 'evict', 'archive', 'pool' (case-insensitive) en la ventana.
# P9 (receta de reproduccion, sin causa especulada): CONTROL-H3 solo-texto de forma identica al caso con imagenes -
#   PROBE_TOKS (160000) tokens de texto, cero imagenes, 3 conversaciones frescas + 2 resumes desde el turno 1 tras un
#   idle de PROBE_GAP (150 s) para reproducir la presion de archive; mide 200s, health 200 y ausencia de CUDA
#   error / watchdog / launch failure. Env exacto: PROBE_HEAVY=1 PROBE_TOKS=160000 PROBE_GAP=150 ./vision_pptp_probes.sh.
#   El stall de 66 s/token del 2026-11-20 se reprodujo con esta forma; la causa sigue sin determinar (no se afirma).
#   PROBE_HEAVY=1 habilita ADEMAS P8/P9 (K5-B/K5-C del review; SOLO en ventana aprobada):
#     P8 = checkpoint-resume SOLO TEXTO >150K tok (detector de sobre-disparo del clamp: cached debe
#          seguir >0); P9 = CONTROL-H3, forma identica solo-texto cero imagenes con presion de archive
#          (FAIL duro => supervivencia del clamp no evaluable). Env: PROBE_TOKS (160000), PROBE_GAP (150).
#     Sin PROBE_HEAVY ambas se registran SKIP y no gastan ni una request (el gate normal no cambia).
#   DEGRADED-TEXT: si una respuesta lleva 'image omitted' la sonda se etiqueta DEGRADED-TEXT
#     (degradacion de texto pre-flip, no crash).
#   Sales: probes-<TS>/ logs por sonda + table.txt/00-summary.txt; exit 0 iff sin FAIL duro.
set -u
C=${PROBE_C:-qengine-pp3tp2-vision}
API=${PROBE_API:-http://127.0.0.1:8000}
BUILD_SHA=${PROBE_BUILD:-2a80db2}                      # prefijo banner [box] build del candidato (P0)
DATA=${PROBE_DATA:?PROBE_DATA=<dir with test_screen.png> (the old /home/cristian/qe-int8-split tree is gone)}
OUTBASE=${PROBE_OUT:?PROBE_OUT=<writable dir for probes-<TS>/>}
IMG1=$DATA/test_screen.png
IMG2=${PROBE_IMG2:-$DATA/probe_img2.png}
IMG3=${PROBE_IMG3:-$DATA/probe_img3.png}
PRE=0; [ "${1:-}" = "--pre" ] && PRE=1
if [ -n "${PROBE_MAXTOK:-}" ]; then MT1=$PROBE_MAXTOK; MT2=$PROBE_MAXTOK; MT3=$PROBE_MAXTOK
else MT1=64; MT2=1024; MT3=800; fi
TS=$(date -u +%Y%m%dT%H%M%SZ)
OUT=$OUTBASE/probes-$TS; mkdir -p "$OUT"
RES=$OUT/summary.tsv; : > "$RES"; : > "$OUT/timeline.log"
say(){ printf '%s\n' "$*"; }
now(){ date -u +%FT%TZ; }
mark(){ printf '%-4s %-18s %s\n' "$1" "$2" "$3" | tee -a "$OUT/table.txt"
        printf '%s\t%s\t%s\n' "$1" "$2" "$3" >> "$RES"; }

MODEL=$(curl -s -m 5 "$API/v1/models" | python3 -c 'import json,sys;print(json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null || true)
[ -z "${MODEL:-}" ] && MODEL=qwen3.8-flash-next-qengine

payload(){ # $1 img|-(solo texto) $2 prompt $3 maxtok > json
  python3 - "$MODEL" "$1" "$2" "$3" <<'PY'
import base64,json,sys
model,img,prompt,mt=sys.argv[1:5]
if img=='-': content=prompt
else:
    url='data:image/png;base64,'+base64.b64encode(open(img,'rb').read()).decode()
    content=[{"type":"image_url","image_url":{"url":url}},{"type":"text","text":prompt}]
json.dump({"model":model,"temperature":0,"max_tokens":int(mt),
           "messages":[{"role":"user","content":content}]},sys.stdout)
PY
}
ask(){ # $1 out.json $2 payload.json $3 etiqueta -> timeline.log con ts+http
  local t0 r; t0=$(now)
  r=$(curl -s -m 1800 -H 'Content-Type: application/json' -d @"$2" "$API/v1/chat/completions" -o "$1" -w '%{http_code} %{time_total}s')
  printf '%s start=%s end=%s http_time=%s\n' "$3" "$t0" "$(now)" "$r" >> "$OUT/timeline.log"
}
textof(){ python3 - "$1" <<'PY'
import json,sys
try:
    d=json.load(open(sys.argv[1])); print(d['choices'][0]['message']['content'])
except Exception as e:
    print('<<NO-CONTENT %s>>'%e)
PY
}
ptokof(){ # $1 out.json -> usage.prompt_tokens (0 si no hay)
  python3 - "$1" <<'PY'
import json,sys
try: print(json.load(open(sys.argv[1])).get('usage',{}).get('prompt_tokens',0))
except Exception: print(0)
PY
}
degraded(){ # respuesta de sonda CON imagen degradada: el marcador 'image omitted' en el texto, o
  # prompt_tokens < 150 (la imagen no aporto tokens de vision => el cap la dejo fuera del prompt).
  # Cota: test_screen.png 640x400 codificada son cientos de tokens; plantilla de texto ~40-70.
  local pt; pt=$(ptokof "$1")
  [ "${pt:-0}" -lt 150 ] && return 0
  textof "$1" | grep -qi 'image omitted'
}
httpof(){ # etiqueta desde timeline.log -> codigo http
  grep -m1 "^$1 " "$OUT/timeline.log" | grep -oE 'http_time=[0-9]+' | cut -d= -f2; }

PROMPT1='Describe esta captura de pantalla en una frase.'
PROMPT2='Describe la imagen, despues escribe un ensayo de exactamente 400 palabras sobre fotografia nocturna.'
PROMPT3='Escribe un informe tecnico largo y detallado sobre la planificacion de memoria KV en inferencia distribuida con GPUs.'

setup_imgs(){
  [ -r "$IMG1" ] || { say "ABORTO: falta $IMG1"; exit 2; }
  if [ -s "$IMG2" ] && [ -s "$IMG3" ]; then return 0; fi
  mkdir -p "$PPTP/tests-data"
  if ! python3 - "$IMG2" "$IMG3" <<'PY'
from PIL import Image, ImageDraw
import sys
p2,p3=sys.argv[1:3]
im=Image.new('RGB',(640,400),(24,24,64)); d=ImageDraw.Draw(im)
for i in range(-400,640,16): d.line((i,0,i+400,400),fill=(200,90,30),width=2)
d.rectangle((40,60,300,200),outline=(0,255,180),width=4); d.text((60,80),'QE PROBE IMG2',fill=(255,255,0))
im.save(p2)
im=Image.new('RGB',(512,512),(250,250,250)); d=ImageDraw.Draw(im)
for y in range(512):
    for x in range(512): d.point((x,y),fill=((x*3)%256,(y*5)%256,(x*x+y)%256))
d.ellipse((120,120,392,392),outline=(255,0,0),width=6); d.text((200,250),'PROBE IMG3',fill=(0,0,0))
im.save(p3)
PY
  then
    say 'PIL host fallo: generando con docker run --rm (imagen vision)...'
    docker run --rm -v "$PPTP/tests-data:/d" ghcr.io/bpx03/qengine:1.3.6-vision python3 -c '
from PIL import Image, ImageDraw
im=Image.new("RGB",(640,400),(24,24,64)); d=ImageDraw.Draw(im)
for i in range(-400,640,16): d.line((i,0,i+400,400),fill=(200,90,30),width=2)
d.rectangle((40,60,300,200),outline=(0,255,180),width=4); d.text((60,80),"QE PROBE IMG2",fill=(255,255,0))
im.save("/d/probe_img2.png")
im=Image.new("RGB",(512,512),(250,250,250)); d=ImageDraw.Draw(im)
for y in range(512):
    for x in range(512): d.point((x,y),fill=((x*3)%256,(y*5)%256,(x*x+y)%256))
d.ellipse((120,120,392,392),outline=(255,0,0),width=6); d.text((200,250),"PROBE IMG3",fill=(0,0,0))
im.save("/d/probe_img3.png")'
  fi
  [ -s "$IMG2" ] && [ -s "$IMG3" ] || { say "ABORTO: no se pudieron generar $IMG2 / $IMG3"; exit 2; }
}

p0(){ say '== P0 boot evidence'
  local L enc ban ign pip
  docker logs "$C" > "$OUT/0-full-boot.log" 2>&1
  L=$(cat "$OUT/0-full-boot.log")
  grep -E '\[box\] build|vision encoder|vision ignored|parallel mode|FLASH_PAR=pptp' <<<"$L" > "$OUT/0-boot-evidence.log" || true
  chk(){ if [ "$1" = ok ]; then mark P0 PASS "$2"
         elif [ "$PRE" = 1 ]; then mark P0 "EXPECTED-PRE-FLIP" "$2 (pre-flip: no cuenta como FAIL)"
         else mark P0 FAIL "$2"; fi }
  grep -q 'vision encoder on' <<<"$L" && chk ok '"vision encoder on" presente' || chk no '"vision encoder on" ausente'
  grep -qE "\[box\] build ${BUILD_SHA}" <<<"$L" && chk ok "banner build ${BUILD_SHA} (monta candidata activa)" || chk no "banner [box] build ${BUILD_SHA} ausente (hoy: $(grep -m1 -oE '\[box\] build [0-9a-f]+' <<<"$L" | cut -d' ' -f3))"
  grep -qF -- '--vision ignored' <<<"$L" && chk no '"--vision ignored" PRESENTE (el cap pptp sigue activo)' || chk ok '"--vision ignored" ausente (canal de imagen aceptado)'
  grep -q 'parallel mode' <<<"$L" && grep -q 'FLASH_PAR=pptp' <<<"$L" && chk ok "linea pipeline: $(grep -m1 'parallel mode' <<<"$L" | cut -c1-120)" || chk no 'sin linea pipeline PP x TP (parallel mode/FLASH_PAR=pptp)'
}

p1(){ say '== P1 golden determinism'
  local t0; t0=$(now)
  payload "$IMG1" "$PROMPT1" "$MT1" > "$OUT/1-payload.json"
  ask "$OUT/1-run-a.json" "$OUT/1-payload.json" "p1-a"
  ask "$OUT/1-run-b.json" "$OUT/1-payload.json" "p1-b"
  textof "$OUT/1-run-a.json" > "$OUT/golden-output.txt"
  textof "$OUT/1-run-b.json" > "$OUT/1-run-b.txt"
  if degraded "$OUT/1-run-a.json"; then mark P1 DEGRADED-TEXT "imagen no codificada (prompt_tokens=$(ptokof "$OUT/1-run-a.json") < 150) o marcador 'image omitted' (pre-flip esperado hoy)"
  elif [ "$(httpof p1-a)" != 200 ] || [ "$(httpof p1-b)" != 200 ]; then mark P1 WARN "http!=200 ($(httpof p1-a)/$(httpof p1-b)); ver timeline.log"
  fi
  if diff -q "$OUT/golden-output.txt" "$OUT/1-run-b.txt" >/dev/null && [ -s "$OUT/golden-output.txt" ]; then
    mark P1 PASS "run-a == run-b (determinismo); golden en golden-output.txt"
  else mark P1 FAIL 'run-a != run-b o vacio; diff golden-output.txt 1-run-b.txt'; fi
}

p2(){ say '== P2 text-after-image coherence'
  payload "$IMG1" "$PROMPT2" "$MT2" > "$OUT/2-payload.json"
  ask "$OUT/2-out.json" "$OUT/2-payload.json" "p2"
  textof "$OUT/2-out.json" > "$OUT/2-output.txt"
  if degraded "$OUT/2-out.json"; then mark P2 DEGRADED-TEXT "ensayo sin vision: imagen no codificada (prompt_tokens=$(ptokof "$OUT/2-out.json")) (pre-flip esperado hoy)"
  elif [ "$(httpof p2)" != 200 ] || [ ! -s "$OUT/2-output.txt" ] || grep -q '^<<NO-CONTENT' "$OUT/2-output.txt"; then
    mark P2 FAIL "respuesta vacia/error (http=$(httpof p2)); ver 2-out.json"; return 0
  else mark P2 PASS 'respuesta no vacia sin errores (visual content no verificado a mano: ver 2-output.txt)'; fi
  local W; W=$(wc -w < "$OUT/2-output.txt")
  if [ "$W" -ge 350 ] && [ "$W" -le 450 ]; then mark P2 PASS "palabras=$W en 350-450"
  else mark P2 WARN "palabras=$W fuera de 350-450 (flag; con PROBE_MAXTOK bajo es esperado)"; fi
}

p3(){ say '== P3 concurrency stress'
  local t0 bad st
  t0=$(now)
  payload - "$PROMPT3" "$MT3" > "$OUT/3-payload-text.json"
  payload "$IMG1" "$PROMPT1" "$MT1" > "$OUT/3-payload-img1.json"
  payload "$IMG2" "$PROMPT1" "$MT1" > "$OUT/3-payload-img2.json"
  ( ask "$OUT/3-text.json" "$OUT/3-payload-text.json" "p3-text" ) & local j1=$!
  sleep 2
  ( ask "$OUT/3-img1.json" "$OUT/3-payload-img1.json" "p3-img1" ) & local j2=$!
  sleep 2
  ( ask "$OUT/3-img2.json" "$OUT/3-payload-img2.json" "p3-img2" ) & local j3=$!
  wait $j1 $j2 $j3
  grep -E 'p3-' "$OUT/timeline.log" > "$OUT/3-timeline.log"
  docker logs --since "$t0" "$C" 2>&1 > "$OUT/3-logs-since.log" || true
  docker logs --since "$t0" "$C" 2>&1 | grep -nE 'image prompts are not supported|waited|watchdog|out of memory|OOMKilled|Killed process|CUDA OOM|Traceback' > "$OUT/3-logscan.log" || true
  st=$(docker inspect -f '{{.State.Status}} oom={{.State.OOMKilled}}' "$C" 2>/dev/null || echo gone)
  [ "$(state_running)" = ok ] || { mark P3 FAIL "contenedor tras estres: $st"; return 0; }
  bad=$(cat "$OUT/3-logscan.log")
  if [ -n "$bad" ]; then mark P3 FAIL 'lineas prohibidas en logs (ver 3-logscan.log):'; printf '%s\n' "$bad" | sed 's/^/    /'
  else mark P3 PASS '3 concurrentes OK; sin "image prompts are not supported"/waited/watchdog/OOM/exit en logs'; fi
}
state_running(){ [ "$(docker inspect -f '{{.State.Status}}' "$C" 2>/dev/null)" = running ] && echo ok || echo no; }

p4(){ say '== P4 table growth (3 imagenes secuenciales)'
  rss(){ docker stats --no-stream --format '{{.MemUsage}}' "$C" 2>/dev/null | cut -d/ -f1 | tr -d ' '; }
  local r1 r2 r3 i img
  r1=$(rss); say "  muestra0 (antes): $r1"
  payload "$IMG1" "$PROMPT1" "$MT1" > "$OUT/4-payload-1.json"
  payload "$IMG2" "$PROMPT1" "$MT1" > "$OUT/4-payload-2.json"
  payload "$IMG3" "$PROMPT1" "$MT1" > "$OUT/4-payload-3.json"
  for i in 1 2 3; do
    case $i in 1) img=$IMG1;; 2) img=$IMG2;; 3) img=$IMG3;; esac
    ask "$OUT/4-seq-$i.json" "$OUT/4-payload-$i.json" "p4-seq$i"
    degraded "$OUT/4-seq-$i.json" && mark P4 DEGRADED-TEXT "seq$i: imagen no codificada (prompt_tokens=$(ptokof "$OUT/4-seq-$i.json")) (pre-flip)"
    printf '%s\n' "$(rss)" >> "$OUT/4-rss-after.txt"
  done
  r1=$(printf '%s\n' "$r1")
  { printf '%s\n' "MUESTRA0 $r1"; echo "---MUESTRAS-DESPUES---"; cat "$OUT/4-rss-after.txt"; } > "$OUT/4-rss.txt"
  r2=$(sed -n '$p' "$OUT/4-rss-after.txt")
  local g; g=$(python3 - "$r1" "$r2" <<'PY'
import sys,re
def b(s):
    m=re.match(r'([\d.]+)\s*([KMGT]?i?B)',s,re.I)
    v=float(m.group(1)); u=m.group(2).upper()
    mult={'B':1,'KB':1000,'MB':1000**2,'GB':1000**3,'TB':1000**4,
          'KIB':1024,'MIB':1024**2,'GIB':1024**3,'TIB':1024**4}
    return v*mult.get(u,1)
print(int(b(sys.argv[2])-b(sys.argv[1])))
PY
) || g=0
  printf 'growth_bytes=%s (muestra0=%s ultima=%s)\n' "$g" "$r1" "$r2" >> "$OUT/4-rss.txt"
  if [ "$g" -gt $(( 2 * 1024 * 1024 * 1024 )) ]; then mark P4 WARN "RSS crece $(( g / 1024 / 1024 )) MB > 2 GB (flag; ver 4-rss.txt)"
  else mark P4 PASS "RSS tras 3 imagenes: +$(( g / 1024 / 1024 )) MB (<= 2 GB); muestras en 4-rss.txt"; fi
}

p5(){ say '== P5 reuso estable de un prefijo compartido (imagen + texto identicos)'
  local t0 t1 c2 p2 DEG=0 ev=0 cc
  payload "$IMG1" "$PROMPT1" "$MT1" > "$OUT/5-payload.json"
  t0=$(now)
  # run 1: calienta el prefijo en el engine (imagen + texto identicos, sin gap)
  ask "$OUT/5-run1.json" "$OUT/5-payload.json" "p5-run1"
  sleep 1
  # run 2: la medida; el prefijo del run 1 debe estar vivo salvo desalojo (el gap entre runs es 1 s, no PROBE_GAP)
  t1=$(now)
  ask "$OUT/5-run2.json" "$OUT/5-payload.json" "p5-run2"
  docker logs --since "$t0" "$C" 2>&1 | grep -E '\[chat\]' > "$OUT/5-chat-lines.log" || true
  textof "$OUT/5-run1.json" > "$OUT/5-run1.txt"; textof "$OUT/5-run2.json" > "$OUT/5-run2.txt"
  degraded "$OUT/5-run1.json" && DEG=1
  # cached del run 2: la linea [chat] cuyo prompt es el del payload (pick_cached: la de prompt MAS grande)
  cc=$(grep -oE 'prompt [0-9]+ \(cached [0-9]+' "$OUT/5-chat-lines.log" | tail -1 | sed -E 's/prompt ([0-9]+) \(cached ([0-9]+)/\1 \2/')
  p2=${cc%% * }; c2=${cc##* }
  # marcadores de desalojo en la ventana completa (no solo [chat]): archive / evict / pool
  ev=$(docker logs --since "$t0" "$C" 2>&1 | grep -ciE 'evict|archive|pool') || ev=0
  if [ "$(httpof p5-run2)" != 200 ]; then mark P5 FAIL "run2 http=$(httpof p5-run2); ver 5-run2.json"
  elif [ -z "${cc:-}" ]; then mark P5 FAIL 'sin linea [chat] con cached en la ventana del run 2; ver 5-chat-lines.log'
  elif [ "$c2" -gt 0 ]; then mark P5 PASS "reuso estable: cached=$c2 en el run 2 (prompt=$p2); el prefijo sobrevivio 1 s entre runs"
  elif [ "$DEG" = 1 ]; then mark P5 WARN 'cached=0 con imagen degradada (prefijo trivial): no evaluable'
  elif [ "$ev" -gt 0 ]; then mark P5 EVICTED "cached=0 en el run 2 y $ev lineas de archive/evict/pool en la ventana: el prefijo se perdio por desalojo (win-notes T1), NO por el clamp; ver 5-chat-lines.log"
  else mark P5 FAIL 'cached=0 en el run 2 sin desalojo en la ventana: el prefijo NO se reutilizo (revisar clamp / slot churn); ver 5-chat-lines.log'; fi
  if diff -q "$OUT/5-run1.txt" "$OUT/5-run2.txt" >/dev/null && [ -s "$OUT/5-run1.txt" ]; then
    mark P5 PASS 'run1 == run2 (misma respuesta con el prefijo cacheado)'
  else mark P5 FAIL 'run1 != run2 o vacio (el reuse del prefijo cambio la respuesta)'; fi
}

p6(){ say '== P6 MTP with images'
  docker logs --tail 50 "$C" 2>&1 | grep 'SpecDecoding metrics' > "$OUT/6-specdec.log" || true
  if [ ! -s "$OUT/6-specdec.log" ]; then mark P6 WARN 'sin linea SpecDecoding en tail -50 (poco trafico: reran tras generar)'; return 0; fi
  local al; al=$(tail -1 "$OUT/6-specdec.log" | grep -oE 'Mean acceptance length: [0-9.]+' | awk '{print $4}')
  if [ -z "${al:-}" ]; then mark P6 WARN 'linea SpecDecoding sin campo parseable; ver 6-specdec.log'; return 0; fi
  if python3 -c "import sys; sys.exit(0 if float('$al')>=1.2 else 1)"; then
    mark P6 PASS "acceptance length=$al >= 1.2 (ultimo bloque; ver 6-specdec.log)"
  else mark P6 WARN "acceptance length=$al < 1.2 (depende del contenido; WARN-only)"; fi
}

# ---- sondas pesadas (PROBE_HEAVY=1; revision K5-B/K5-C). Maquina de texto largo identica a
# repro-crash.sh: heuristic de tokens = chars/4, así PROBE_TOKS=160000 -> ~640 KB de prompt. ----
bigtext(){ # $1=file $2=tag: relleno determinista con marcador de conversacion
  python3 - "$1" "$2" "${PROBE_TOKS:-160000}" <<'PY'
import sys
out,tag,toks=sys.argv[1],sys.argv[2],int(sys.argv[3])
unit=("El sistema de memoria KV del motor distribuye paginas de 4 KB entre ranuras conversacionales, "
 "expulsa bloques frios hacia el archivo bajo presion y reanuda desde el ultimo checkpoint cuando la "
 "conversacion marcada como %s vuelve tras un rato inactiva; este parrafo se repite para ocupar contexto. ") % tag
n=toks*4
with open(out,'w') as f:
    w=0
    while w<n:
        f.write(unit); w+=len(unit)
PY
}
bigjson(){ # $1=out.json $2=promptfile $3=maxtok  (un solo mensaje de usuario, solo texto)
  python3 - "$MODEL" "$1" "$2" "$3" <<'PY'
import json,sys
model,out,pf,mt=sys.argv[1:5]
json.dump({"model":model,"temperature":0,"max_tokens":int(mt),
 "messages":[{"role":"user","content":open(pf).read()}]},open(out,'w'))
PY
}
bigjson2(){ # $1=out.json $2=promptfile $3=replyfile $4=followup  (turno de reanudacion: user+assistant+user)
  python3 - "$MODEL" "$1" "$2" "$3" "$4" <<'PY'
import json,sys
model,out,pf,rf,fu=sys.argv[1:6]
try: reply=open(rf).read()
except Exception: reply=''
json.dump({"model":model,"temperature":0,"max_tokens":32,"messages":[
 {"role":"user","content":open(pf).read()},
 {"role":"assistant","content":reply or "(no reply captured)"},
 {"role":"user","content":fu}]},open(out,'w'))
PY
}
followup160(){ python3 -c "import random;random.seed(0xB00C);print(' '.join('w1%03d%02d'%(i,random.randint(0,99)) for i in range(160)))"; }
pick_cached(){ # lineas [chat] -> "prompt cached" de la linea con prompt MAS grande (la de la sonda)
  python3 - "$1" <<'PY'
import re,sys
best=(-1,None)
for ln in open(sys.argv[1],errors='ignore'):
    m=re.search(r'prompt (\d+) \(cached (\d+)',ln)
    if m and int(m.group(1))>best[0]: best=(int(m.group(1)),int(m.group(2)))
print('' if best[1] is None else '%d %d'%best)
PY
}

p8(){ say '== P8 checkpoint-resume SOLO TEXTO (K5-B: detector de sobre-disparo del clamp)'
  [ "${PROBE_HEAVY:-0}" = 1 ] || { mark P8 SKIP "requiere PROBE_HEAVY=1 (prefills de ~${PROBE_TOKS:-160000} tok; no gastar el soak fuera de ventana)"; return 0; }
  local t1 pc c
  bigtext "$OUT/8-prompt.txt" P8TEXTO
  bigjson "$OUT/8-p1.json" "$OUT/8-prompt.txt" 32
  ask "$OUT/8-r1.json" "$OUT/8-p1.json" "p8-turno1"
  [ "$(httpof p8-turno1)" = 200 ] || { mark P8 FAIL "turno1 http=$(httpof p8-turno1); nada que reanudar"; return 0; }
  textof "$OUT/8-r1.json" > "$OUT/8-reply.txt"
  say "  idle ${PROBE_GAP:-150}s (mas alla del reclaim; presion de archive como en el incidente)"
  sleep "${PROBE_GAP:-150}"
  bigjson2 "$OUT/8-p2.json" "$OUT/8-prompt.txt" "$OUT/8-reply.txt" "$(followup160)"
  t1=$(now)
  ask "$OUT/8-r2.json" "$OUT/8-p2.json" "p8-resume"
  docker logs --since "$t1" "$C" 2>&1 | grep -E '\[chat\]' > "$OUT/8-chat.log" || true
  pc=$(pick_cached "$OUT/8-chat.log"); c=${pc##* }
  if [ "$(state_running)" != ok ]; then mark P8 FAIL "contenedor caido tras el resume de texto puro (el clamp no debe poder causar esto; ver log del servidor)"
  elif [ -z "${pc:-}" ]; then mark P8 WARN "sin linea [chat] con cached en la ventana del resume (grep manual 8-chat.log)"
  elif [ "${pc%% *}" -lt $(( ${PROBE_TOKS:-160000} / 2 )) ]; then mark P8 WARN "linea [chat] con prompt=${pc%% *} demasiado pequena para ser el resume (traffic del soak tapa la ventana; reran)"
  elif [ "$c" -gt 0 ]; then mark P8 PASS "resume de texto puro prompt=${pc%% *} cached=$c>0: el clamp NO dispara sobre texto (correcto)"
  else mark P8 FAIL "resume de texto puro prompt=${pc%% *} cached=0: clamp disparado sobre texto (over-fire) o reuse roto; ver 8-chat.log"; fi
}

p9(){ say '== P9 CONTROL-H3: forma identica solo-texto, cero imagenes (K5-C; FAIL duro => clamp no evaluable)'
  [ "${PROBE_HEAVY:-0}" = 1 ] || { mark P9 SKIP "requiere PROBE_HEAVY=1"; return 0; }
  local t0 bad n
  t0=$(now); bad=0
  for n in A B C; do
    bigtext "$OUT/9-prompt$n.txt" "CTRL-$n"
    bigjson "$OUT/9-conv$n.json" "$OUT/9-prompt$n.txt" 32
    ask "$OUT/9-r$n.json" "$OUT/9-conv$n.json" "p9-conv$n"
    textof "$OUT/9-r$n.json" > "$OUT/9-reply$n.txt"
  done
  say "  idle ${PROBE_GAP:-150}s (misma presion de archive que P7/P8)"
  sleep "${PROBE_GAP:-150}"
  for n in A B; do
    bigjson2 "$OUT/9-res$n.json" "$OUT/9-prompt$n.txt" "$OUT/9-reply$n.txt" "$(followup160)"
    ask "$OUT/9-r2$n.json" "$OUT/9-res$n.json" "p9-res$n"
  done
  payload - 'ping' 8 > "$OUT/9-health.json"
  ask "$OUT/9-health-r.json" "$OUT/9-health.json" "p9-health"
  docker logs --since "$t0" "$C" 2>&1 | grep -nE 'CUDA error|unspecified launch failure|watchdog|waited |image prompts are not supported|Traceback|\[fatal\]' > "$OUT/9-logscan.log" || true
  for n in A B C; do [ "$(httpof p9-conv$n)" = 200 ] || bad=1; done
  for n in A B; do [ "$(httpof p9-res$n)" = 200 ] || bad=1; done
  [ "$(httpof p9-health)" = 200 ] && [ "$(state_running)" = ok ] || bad=1
  [ -s "$OUT/9-logscan.log" ] && bad=1
  if [ "$bad" = 1 ]; then
    mark P9 FAIL "CONTROL-H3 FALLO: la forma solo-texto (CERO imagenes) no sobrevive => H1 presumiblemente muerta; la supervivencia del clamp NO vale nada (escalar K4/K5-F; ver 9-logscan.log + timeline.log)"
    say '  *** CONTROL-H3 DURO: sin este control verde, P7 verde solo prueba que el clamp esconde la forma. ***'
  else mark P9 PASS "CONTROL-H3: forma identica solo-texto sobrevive (prefills+idle+resumes+health 200, sin lineas prohibidas); P7/P8 quedan adjudicables a H1"; fi
}

say "# probes.sh vision-pptp TS=$TS pre=$PRE contenedor=$C api=$API build_esperada=$BUILD_SHA maxtok(MT1/MT2/MT3)=$MT1/$MT2/$MT3 heavy=${PROBE_HEAVY:-0} toks=${PROBE_TOKS:-160000} gap=${PROBE_GAP:-150}"
say "# out: $OUT"
setup_imgs
for pr in ${PROBE_ONLY:-p0 p1 p2 p3 p4 p5 p6 p8 p9}; do $pr; done
say ''
say "===== RESUMEN probes $TS ====="
{ printf 'PROBE\tSTATUS\tNOTA\n'; sort -s -k1,1 "$RES"; } > "$OUT/00-summary.txt"
column -t -s $'\t' "$OUT/00-summary.txt" 2>/dev/null || cat "$OUT/00-summary.txt"
cp "$OUT/00-summary.txt" "$OUT/00-summary-cols.txt" 2>/dev/null
say '== archivos:'; ls -la "$OUT" | tee "$OUT/00-files.txt" >/dev/null; cat "$OUT/00-files.txt"
if awk -F'\t' '$2=="FAIL"{f=1} END{exit !f}' "$RES"; then say 'RESULT: HAY FAIL DURO'; exit 1
else say 'RESULT: OK (sin FAIL duro)'; exit 0; fi
