> Deutsche Originalfassung. Die maßgebliche, korrigierte Version ist
> [`README.md`](README.md) (Englisch).

# Qwen4-35B-A3B in Q8 auf einer DGX Spark (GB10) — gemessenes Rezept

Ein Rezept, das nicht auf Herstellerangaben beruht, sondern auf Messungen auf einer
einzigen Maschine. Jede Zahl hier ist auf dieser GB10 entstanden, mit dem genannten
Build und den genannten Flags. Wo etwas geschätzt oder von fremder Hardware
übernommen ist, steht das ausdrücklich dabei.

**Ergebnis in einem Satz:** 58 GiB Gewichte in Q8, 393k Token Kontext, **48 tok/s
Einzelstrom** (mit dem DFlash2-Drafter **72 tok/s auf Code**), **98 tok/s bei
vier parallelen Strömen**, **2.177 tok/s Prefill bei
8k (1.962 bei 86k)**, 36 s Ladezeit — auf 121 GB gemeinsamem LPDDR5X-Speicher,
ohne HBM.

![Qwen4-35B-A3B in Q8 auf einer DGX Spark GB10 — gemessene Kernzahlen](docs/img/hero.png)

---

## 1. Kurzfassung

| Größe | Wert | Anmerkung |
|---|---|---|
| Decode, 1 Stream | **47–49 tok/s** | MTP aktiv, mean len 1,88 |
| Decode, 1 Stream, Code | **72–74 tok/s** | DFlash2 n=7, `p_min 0,4` (+36 % gegenüber MTP) |
| Decode, 1 Stream, Prosa | 39 tok/s | DFlash2 ist auf Prosa langsamer (−17 %); dort MTP nehmen |
| Decode, 4 Streams | **98,6 tok/s** aggregiert | 2,1× Single-Stream |
| Prefill, 8k Prompt | **2.177 tok/s** | batch 4096 / ubatch 2048 |
| Prefill, 33k Prompt | **2.080 tok/s** | −4,5 % gegenüber 8k |
| Prefill, 86k Prompt | **1.962 tok/s** | −10 % gegenüber 8k, 44,9 s |
| Prefill-Decke (Bandbreite) | ~13.800 tok/s | theoretisch |
| Kaltstart, echter 86,7k-Turn | **48,5 s** | 86k-Benchmark: 44,9 s Wandzeit (43,8 s Prefill + ~1 s Overhead); vorher 66,9 s |
| Modell-Ladezeit | 36,1 s | warmer Page-Cache |
| Kontext | 393.216 Token, unified | ein gemeinsamer Pool für 2 Slots |
| Speicher | ~105 von 121 GB belegt | 11–20 GB verfügbar |
| Leistung / Temperatur | 36–65 W / 67 °C | 2.522 von 3.003 MHz |
| MTP-Trefferquote | Median 85 % (p10 59, p90 95) | mean len 1,78–1,95, n=263 |

---

## 2. Hardware und Software

| | |
|---|---|
| Gerät | NVIDIA DGX Spark, GB10 (Grace-Blackwell, aarch64) |
| Speicher | 121 GiB nutzbar, LPDDR5X, **273 GB/s**, kein HBM |
| CPU | 20 Kerne (Arm) |
| OS | Ubuntu 24.04.5 LTS, Kernel 7.0.0-1025-nvidia |
| Treiber | 580.178.04 |
| CUDA | 13.0 |
| llama.cpp | `1.1.1-dev`, Commit `1579b02` |
| Build | `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121 -DCMAKE_BUILD_TYPE=Release`, cmake 3.28.3 |

Der entscheidende Punkt der Hardware: **kein HBM**. Die 273 GB/s sind der
Flaschenhals für alles, was pro Token die Gewichte liest — und der Grund, warum
dieses Modell hier nur mit einem MoE-und-MTP-Trick schnell wird.

---

## 3. Das Modell

`Qwen4-35B-A3B`, Unsloth Dynamic **UD-Q8_K_XL**, zwei Shards:

```
Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf   40,5 GB
Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf   21,8 GB
mmproj-F16.gguf                                  Vision-Projektor
```

Zusammen **62,3 GB auf Platte = 58,0 GiB Gewichte**.

Wichtige Metadaten (aus dem GGUF gelesen):

| | |
|---|---|
| Blöcke | 41 |
| Experten | 256, davon **8 aktiv** pro Token |
| Embedding | 2048 |
| Attention-Heads | 16, KV-Heads 2 |
| Key-/Value-Länge | 256 |
| Trainierter Kontext | 1.048.576 |
| `qwen4exp.attention.indexer.top_k` | **2048** |

41 = 40 Transformer-Blöcke (10 × [3 Gated DeltaNet + 1 Sparse Attention]) plus
der 1-Layer-MTP-Kopf. §5 und §8.2 zählen die 40 Blöcke.

### Warum Q8

Weil es die Qualitätsvariante ist und auf dieser Maschine passt. Die Rechnung:

```
58,0 GiB Gewichte
− 20,3 GiB PLE-Tabelle   (wird indexiert, nicht pro Token gelesen)
−  4,3 GiB dichte Teile
= 33,4 GiB Experten
```

Pro Token werden also gelesen:

```
4,3 GiB (dicht) + 33,4 GiB × 8/256 (Experten) = 5,34 GiB  (= 5,74 GB)
5,74 GB / 273 GB/s = 21,0 ms  →  Decke 47,6 tok/s
```

Mit MTP (siehe unten) hebt sich das theoretisch auf ~90 tok/s, weil ein
Vorwärtspass im Schnitt 1,88 Token liefert. Gemessen werden 47–49 — also rund
**54 % dieser Decke**. Der Rest geht an KV-Reads, Sampling, Scheduling und die
Tatsache, dass die 273 GB/s ein Datenblattwert sind; real erreichbar sind auf
LPDDR5X eher 200–240 GB/s, womit die Lücke kleiner wird.

---

## 4. Der Startbefehl

Die vollständige Unit liegt als [`qwen4-llama.service`](qwen4-llama.service)
(MTP) und [`qwen4-llama-dflash2.service`](qwen4-llama-dflash2.service)
(DFlash2) bei. Eine von beiden nehmen, nicht beide.

```
llama-server \
  -m .../UD-Q8_K_XL-00001-of-00002.gguf \
  --mmproj .../mmproj-F16.gguf \
  --alias Qwen4-35B-A3B \
  -ngl 99 \
  --ctx-size 393216 --parallel 2 --kv-unified \
  --batch-size 4096 --ubatch-size 2048 \
  --cache-ram 24576 \
  --jinja --flash-attn on --lazy-mode off \
  --spec-type draft-mtp --spec-draft-n-max 1 \
  --threads 20 --host 0.0.0.0 --port 8000 --metrics
```

`--host 0.0.0.0` macht den Server ohne Authentifizierung über alle Schnittstellen
der Maschine erreichbar. In einem vertrauenswürdigen Heimnetz ist das
vertretbar; wenn nicht, `--api-key` ergänzen (der Server verlangt ihn dann) oder
auf `127.0.0.1` binden und über einen Tunnel zugreifen.

Viel Code? Dann die Spec-Zeile ersetzen:

```
  --spec-type draft-dflash2 --spec-draft-n-max 7 \
  --spec-draft-p-min 0.4 \
  --model-draft .../dflash2-Q8_0.gguf \
```

§5 hat die Messungen und den Trade-off hinter dieser Wahl. Die Flag-Namen wurden
mit `llama-server --help` bei Commit `1579b02` geprüft; upstream benennt sie
gelegentlich um, also die eigene Version gegenchecken.

### Jede Zeile, und warum sie so aussieht

| Flag | Warum |
|---|---|
| `-ngl 99` | alles auf die GPU; bei unified memory ist das der einzige sinnvolle Wert |
| `--ctx-size 393216` | 393k Token Pool. Kostet beim Start RAM, nicht pro Anfrage |
| `--parallel 2` | zwei Slots. 4 Ströme gehen trotzdem (Queue), 2 reichen fürs Aggregat |
| `--kv-unified` | **Pflicht** bei mehreren Slots mit langem Kontext: ein gemeinsamer KV-Pool statt fester Teilung |
| `--batch-size 4096 --ubatch-size 2048` | der optimale Bereich, siehe Tuning-Tabelle |
| `--cache-ram 24576` | 24 GB KV-Zustände im Host-RAM; macht Folgeanfragen zum Cache-Treffer |
| `--jinja` | nötig für Tool-Calling und die Denk-Steuerung |
| `--flash-attn on` | ohne FA ist Prefill deutlich langsamer |
| `--lazy-mode off` | auf der GB10 gemessen besser; `on` kostet Durchsatz |
| `--spec-type draft-mtp --spec-draft-n-max 1` | MTP mit **einem** Draft-Token. `2` ist langsamer. Bei viel Code gegen den DFlash2-Block oben tauschen |
| `--threads 20` | alle Kerne |

### Tuning, das etwas gebracht hat

| Änderung | Prefill (8k) | Kaltstart 86k | RAM |
|---|---|---|---|
| Ausgangszustand (131k ctx, 1 Slot) | 1.728–1.742 tok/s | 66,9 s | — |
| **393k ctx + `--kv-unified` + b4096/ub2048** | **2.177** | **44,9 s** | ~100 GB |
| zusätzlich b8192/ub4096 | im A/B-Lauf +2 % | — | +9 GB → **verworfen** |

Die Flags wurden als Gruppe geändert; einzeln isoliert haben wir sie nicht.
Plausibel sind die Ubatch-Größe (mehr Token pro Kernel-Aufruf) und
`--kv-unified` (keine feste Teilung zwischen den Slots); die Kontextgröße selbst
gehört nicht dazu, denn Prefill ist hier kernel-gebunden, nicht
bandbreitengebunden (siehe §6). Der separate b8192/ub4096-Test stützt das: eine
weitere Verdopplung brachte nur 2 %.

---

## 5. Zwei Drafter, eine Entscheidung: MTP oder DFlash2

llama.cpp unterstützt beide Drafter, und beide laufen auf dieser Box. DFlash2
braucht eine eigene Modelldatei (431 MB). Sie gewinnen auf unterschiedlichen
Lasten — das ist eine Entscheidung, kein Ranking.

### MTP — der sichere Default

MTP (Multi-Token Prediction) steckt im Modell. Das Modell sagt das nächste Token
voraus, der Server prüft mehrere auf einmal:

```
n = 263 Messungen
draft acceptance: median 0,85 | p10 0,59 | p90 0,95
mean len:         1,78–1,95
```

Praktisch: **jeder Vorwärtspass liefert ~1,9 Token**. Ohne MTP läge der Decode
bei ~25 tok/s. Mit MTP: 47 tok/s auf dem Prosa-Prompt, 54 auf Code.

**Aber:** `--spec-draft-n-max 2` ist messbar schlechter als `1`. Zwei geratene
Token treffen zu selten, und der Prüfaufwand steigt.

### DFlash2 — der Code-Hebel

DFlash2 ist ein eigener Drafter (431 MB, `dflash2-Q8_0.gguf` — ein 5-Layer-
`DFlash2DraftModel`, das die Ziel-Layer 19/23/27/31/35 liest). Er entrauscht einen
**Block von 8** (`dflash.block_size = 8`), also maximal 7 Draft-Token. Er lohnt
sich nur bei voller Blockbreite und mit Konfidenz-Schwelle — unser erster Test
mit n=2/3 und `p_min 0` verlor insgesamt (Code +9 %, Prosa −23 %). Der faire Test, gleiche Prompts,
`temperature=0`, `max_tokens=400`, einzeln nacheinander:

| Drafter | Code, 400 Tok | Prosa, 400 Tok | Acceptance (Code / Prosa) |
|---|---|---|---|
| MTP, n=1 | 54,3 tok/s | **47,4 tok/s** | 97 / 69 % |
| DFlash2, n=7, `p_min 0,30` | 70,8 | 36,2 | 44 / 17 % |
| DFlash2, n=7, `p_min 0,40` | **73,8** | 39,2 | 50 / 34 % |
| DFlash2, n=7, `p_min 0,50` | 72,6 | 39,4 | 59 / 46 % |
| DFlash2, n=7, `p_min 0,60` | 67,8 | 38,5 | 69 / 58 % |
| DFlash2, n=7, `p_min 0,70` | 60,9 | 36,2 | 73 / 68 % |

Die Zeilen `0,40` und `0,50` sind Mittel aus drei bis vier Läufen (±1,5 tok/s auf
Code), die übrigen Einzelläufe. Der optimale Bereich liegt bei
`p_min 0,40–0,50`, und der Regler ist steil: 0,1 zu hoch kostet 5–10 %.
`n_max` unter 7 bringt nichts — 5, 6 und 7 unterscheiden sich bei `p_min 0,5`
um etwa 1 tok/s, und 7 ist das Maximum, das die Blockgröße zulässt.

![DFlash2 gegen MTP auf Code und Prosa, gleiche Prompts und Einstellungen](docs/img/drafter.png)

### Welchen nehmen

| Last | Drafter | Flags |
|---|---|---|
| Chat, Prosa, Zusammenfassungen, lange Texte | **MTP** | `--spec-type draft-mtp --spec-draft-n-max 1` |
| Code, Agenten-Tool-Schleifen, strukturierte Ausgabe | **DFlash2** | `--spec-type draft-dflash2 --spec-draft-n-max 7 --spec-draft-p-min 0.4 --model-draft .../dflash2-Q8_0.gguf` |

DFlash2 ist **+36 % auf Code** und **−17 % auf Prosa** gegenüber MTP. Wer
überwiegend Code schreibt oder einen Agenten fährt, nimmt DFlash2; wer
überwiegend Prosa schreibt, nimmt MTP. Beide liefern saubere Ausgabe, und beide
rufen Werkzeuge korrekt auf — geprüft mit einem Wetter-Tool und einem
`Bash`-Tool, beide mit `finish_reason: tool_calls`.

### Eine ehrliche Einschränkung

Bei `temperature=0` liefern die beiden Drafter **nicht** denselben Text. MTP ist
über Neustarts hinweg bit-identisch. DFlash2 ist pro Konfiguration ebenfalls
deterministisch — gleiches `p_min`, gleiche Bytes — aber seine Code-Ausgabe
unterscheidet sich in etwa 12 % der Zeichen von MTP, bei Prosa deutlich stärker.
Beides ist zusammenhängend und gültig; die Abweichung ist ein anderes, aber
gleichwertiges Beispiel, kein kaputter Code.

Die Ursache ist der Hybrid-SSM-Zustand: 30 der 40 Transformer-Blöcke sind Gated
DeltaNet, und nach einem abgelehnten Draft muss der rekurrente Zustand exakt
zurückgerollt werden. Das Modell setzt `n_rs_seq = n_max`, und der Build beachtet
das — der Pfad wird also unterstützt. Byte-identische Wiederholungen beweisen,
dass er **deterministisch** ist, nicht dass er **äquivalent zum
nicht-spekulativen Greedy** ist: würden beide Drafter greedy verifizieren und
exakt zurückrollen, müssten DFlash2 und MTP dieselben Token liefern, und das tun
sie nicht. Gegen eine Baseline ohne Drafter haben wir DFlash2 nicht geprüft. Wer
das braucht, schaltet die Spekulation ab (`--spec-type none`) und vergleicht.

Und: ein voller NVFP4-Stack meldet für denselben Drafter nur **+2 %** (49,1 vs.
48,1 tok/s) — DFlash2 ist ein Q8-/Code-Hebel, kein allgemeiner.

---

## 6. Warum Prefill nicht schneller wird

Das ist der interessanteste Teil, weil er die Grenze erklärt statt sie zu beklagen.

Pro 2048er-Ubatch müssen die Gewichte einmal durch den Speicher (alle außer der
PLE-Tabelle, die zeilenweise indexiert wird):

```
37,7 GiB = 40,5 GB pro Chunk / 273 GB/s = 148 ms  →  Decke 13.800 tok/s
gemessen bei 33k: 2.080 tok/s  →  15 % Auslastung
```

Zwei Einschränkungen derselben Messung, damit die Zahl nicht zu gut aussieht:
der Prefill fällt mit der Kontextlänge — 2.177 tok/s bei 8k, 2.080 bei 33k, 1.962
bei 86k. Und derselbe 86k-Prompt ergab zweimal gemessen 1.962 tok/s (44,9 s) als
nackter synthetischer Prompt und 1.790 tok/s (48,5 s) als echter Qoder-Turn mit
Systemprompt und Tools. Ehrlich ist also die Spanne 1.800–2.000 tok/s.

15 % Bandbreite heißt: **es ist kein Bandbreitenproblem.** Es ist Rechenzeit.

Der Grund ist die MoE-Struktur in llama.cpp: pro Layer und Experte ein eigenes
kleines GEMM. Bei 256 Experten × 41 Layern sind das pro Chunk **~10.500 winzige
Matrixmultiplikationen** (je ~64×512×2048). Die beschäftigen die Tensorcores
kaum. vLLM bündelt dieselbe Arbeit in einen fused-MoE-Kernel und kommt deshalb
auf das 1,9- bis 2,5-fache.

Kontrolliert und ausgeschlossen:

| Verdacht | Messung | Ergebnis |
|---|---|---|
| Thermik/Power | 36–65 W, 67 °C, 2.522/3.003 MHz | kein Limit |
| Kontextlänge | 49,5 tok/s bei 93k vs. 47,7 bei 1k | ~4 %, irrelevant |
| Kleine Prompts | Kosten pro Token steigen bei kurzen Prompts | Ubatch-Unterfüllung, kein Fehler |

![Prefill-Durchsatz über der Prompt-Länge und der Prefix-Cache-Effekt](docs/img/chart.png)

---

## 7. Client-Anbindung: das, was in keinem Benchmark steht

Ein Agenten-Client (hier Qoder) verhält sich anders als ein Chatfenster. Fünf
Dinge muss man dort einstellen, sonst verschenkt man den Großteil der Leistung.

### 7.1 Kontextfenster richtig setzen

Der Client verdichtet den Verlauf bei ~80 % des eingetragenen Fensters. Steht
dort 120k, wird bei **96k** zusammengefasst — mitten in der Arbeit, mehrfach pro
Sitzung. Mit 200k passiert das erst bei ~160k. Das Fenster kostet **keinen**
zusätzlichen RAM, weil der KV-Pool ohnehin komplett reserviert wird.

### 7.2 Tool-Definitionen sind der zweite große Posten

In einem Agenten-Prompt stecken 20–24k Token reine Werkzeugschemata. Eine
Auswertung unserer eigenen Client-Logs fand **14 Werkzeuge, die nie oder fast
nie benutzt wurden** (VideoGen, create_team_task, TaskCreate, NotebookEdit,
ImageSearch, Monitor …). Rausnehmen spart **5–5,6k Token pro Anfrage** —
dauerhaft, ohne Qualitätsverlust.

### 7.3 Der Prefix-Cache-Trick (der wichtigste Fund)

**Regel: Zusatzanweisungen niemals in den Systemprompt schreiben. Immer ans Ende
der letzten Nutzernachricht.**

Der Grund ist der KV-Cache. llama.cpp erkennt einen Prompt wieder, wenn sein
Anfang byte-identisch zum vorherigen ist. Gemessen auf dieser Maschine:

```
Anfrage A (kalt)              48.587 Token → 24,3 s
Anfrage B (A + 383 Token Tail) 48.970 Token →  0,6 s   (nur 383 neu gerechnet)
```

Faktor 40 in der Zeit, 127× weniger gerechnete Token. Wird dagegen der Systemprompt verändert — auch nur ein angehängter
Satz — ist der Cache ab Byte 0 ungültig, und der komplette Verlauf wird neu
gerechnet. Bei einer echten ~88k-Verdichtung war das der Unterschied zwischen
**0,6 s (Cache-Treffer) und 40–48 s (kalt)**.

Wer also eine Zusammenfassung, eine Sprachvorgabe oder eine Formatregel in den
Agenten-Prompt injiziert, hängt sie an die letzte Nachricht:

```python
def regel_anhaengen(payload, regel):
    """Regel ans ENDE der letzten Nutzernachricht - nicht in den Systemprompt.
    Sonst bricht der Prefix und llama.cpp evaluiert den Verlauf neu."""
    for m in reversed(payload.get("messages") or []):
        if m.get("role") != "user":
            continue
        if isinstance(m.get("content"), str):
            m["content"] = m["content"].rstrip() + regel
            return True
        if isinstance(m.get("content"), list):
            m["content"].append({"type": "text", "text": regel})
            return True
    return False
```

Dieselbe Falle gilt für Werkzeugschemata: sie stehen bei Qwen im Systemblock.
Sie bei der Verdichtung wegzulassen spart 15k Token, bricht aber den Prefix und
kostet dadurch 40 s. **Drinlassen ist schneller als weglassen.**

### 7.4 Verdichtung selbst

Eine Verdichtung braucht kein Denken. `enable_thinking=false` und ein hartes
`max_tokens` machen aus einem minutenlangen Nachdenken eine 5-Sekunden-Sache.
Die Qualität der Zusammenfassung ändert sich dadurch nicht messbar.

### 7.5 Denkblöcke nicht zurückspiegeln

Der Server warnt beim Start selbst: *„chat template supports preserving reasoning,
it is enabled by default (may use more tokens, disable via `--no-reasoning-preserve`)"*.
In einem Agenten-Loop mit 20 Turns heißt das: die Denkblöcke aller vorherigen
Turns wandern bei jeder Anfrage wieder in den Prompt. Abschalten — entweder per
Flag am Server oder im Client (`preserve_thinking=false`). Wir haben die
Ersparnis nicht isoliert, aber sie skaliert mit der Turn-Zahl: es ist das
angesammelte Denken der ganzen Session, nicht nur des aktuellen Turns.

---

## 8. Wie es sich vergleicht: vLLM, Basalt und wo die Lücke wirklich sitzt

Alles in diesem Abschnitt kommt von **fremden Rechnern** — identische Hardware,
identisches Modell, wo angegeben. Es ist als fremde Zahl markiert und nicht mit
unseren eigenen Messwerten vermischt.

### 8.1 Dasselbe Modell, drei Runtimes

| | llama.cpp Q8 (hier) | vLLM FP8 | vLLM NVFP4 |
|---|---|---|---|
| Prefill, 8–9,6k Prompt | 2.177 tok/s @8k | ~4.090 | **~5.376** |
| Decode 1 Stream | **47–49** | 42,2 | 48,1 |
| Decode 4 Streams | 98,6 | 102,1 | **140,9** |
| TTFT, kalt ~9,6k Prompt | ~4,4 s | 2,36 s | **1,79 s** |
| KV-Pool | 393k, 2 Slots | 3,15 Mio. Token | 3,58 Mio. Token |
| Gewichte | 58,0 GiB | 40,7 GiB | 24,8 GiB |
| RAM frei am Tiefpunkt | 11 GB | 33 GB | 40 GB |
| Qualität | Q8, unverändert | FP8, unverändert | **umgerechnet, ohne Evals** |

Die ehrliche Einordnung: **Single-Stream ist Gleichstand.** Unsere 47–49 tok/s
gegen deren 48,1 liegen im Rauschen. Die Lücken sind Prefill (2–2,5×) und vier
Ströme (+43 %), und beide kommen aus derselben Ursache: NVFP4 hat 24,8 GiB
Gesamtgewichte gegen unsere 58 GiB, streamt pro Vorwärtspass also etwa 2,4 GB
gegen unsere 5,74 GB. Das ist die Physik aus §3, kein Tuning-Fehler.

Zwei nützliche Bestätigungen aus deren Messungen:

- **MTP-Tiefe 1 ist auf der GB10 richtig.** Deren Sweep: MTP aus → 30,6 tok/s,
  MTP 1 → 41–43, **MTP 3 → 35,0** (und 81,5 aggregiert bei vier Strömen,
  *schlechter* als ganz ohne MTP). Die Box ist bandbreitenbegrenzt, jeder
  zusätzliche Draft-Token kostet einen vollen Verify-Pass. Unser `n_max 1` ist
  kein Kompromiss, sondern das Optimum.
- **Die 20,5-GB-N-Gram-Tabelle kostet ~33 GiB des Budgets** im Unified Memory.
  Deshalb lagern sie sie auf Platte aus (`--engram-config
  '{"disk_offload":true}'`) und bekommen 5,3× mehr KV bei −1,5 % Decode. Das
  llama.cpp-Äquivalent ist `--lazy-mode on`.

### 8.2 Eine dritte Engine: Basalt

Basalt ist eine Blackwell-native Engine, die MoE-Experten resident hält. Sie fährt
nicht diesen Checkpoint, sondern **Qwen3.8-Flash-Next** — die Architektur, auf der
Qwen4 aufbaut (40 Layer = 10 Blöcke aus 3 Gated DeltaNet + 1 Sparse-Attention-
Layer). Auf einem GB10-Fork:

| Workload, ein Strom | 8k Kontext | 262k Kontext |
|---|---|---|
| Chat | 59,8 tok/s | 58,5 |
| Code | 83,6 | 82,0 |
| Agent (Tool-Calls) | 79,2 | 78,5 |

Ein zweiter Nutzer auf einer anderen GB10-Box meldet 77,6 Code / 60,5 Prosa /
99,9 langes Coding bei ~74 % Acceptance. **Der Decode fällt von 8k auf 262k
praktisch nicht ab** — genau die Form, die ein Agenten-Client braucht.

Als Richtung behandeln, nicht als Drop-in: Es ist ein Fork eines Arm-Ports, es
nutzt ein eigenes Pack-Format statt GGUF, und die Zahlen gelten für einen anderen
(wenn auch eng verwandten) Checkpoint. Das A/B desselben Autors gegen vLLM zeigt
außerdem vLLM vorn bei vier gleichzeitigen kurzen Ausgaben — „schneller" hängt
also von der Last ab.

### 8.3 Was das für ein Q8-Rezept bedeutet

Wer maximale Qualität pro Token auf einer Spark will und ~48 tok/s akzeptiert,
ist mit diesem Rezept nahe am eigenen Limit: ein Vorwärtspass streamt 5,74 GB,
und bei 1,88 Token pro Pass und 48 tok/s sind das **~146 GB/s, etwa 53 %** der
273 GB/s aus dem Datenblatt. §3 setzt die MTP-Decke bei ~90 tok/s an; wir
erreichen davon ~54 %, der Rest ist KV-Lesen, Sampling und Scheduling. DFlash2
zeigt, dass die Decke von der Last abhängt — auf Code sind es 74 tok/s (§5).

Wer Durchsatz will, dessen Hebel sind **Bytes pro Token**, nicht Flags: NVFP4
hat 24,8 GiB Gesamtgewichte gegen unsere 58 GiB, streamt pro Vorwärtspass also
etwa 2,4 GB gegen unsere 5,74 GB. Das hebt den Vier-Stream-Durchsatz um ~43 %
und senkt die Prefill-Zeit um ~60 % (2,5-facher Durchsatz). Das ist ein anderes
Rezept mit einer anderen Qualitätsaussage, und es sollte auch so gemessen werden.

Für ein Rezept, das „Q8 = Qualitätsvariante" verspricht, wäre NVFP4 ein Bruch:
die Expertengewichte werden umgerechnet, und es gibt für diese Variante keine
veröffentlichten Qualitätsmessungen.

Bekannte Fallstricke des vLLM-Wegs auf der GB10 (aus der Referenz, nicht selbst
getestet): die Engram-Tabelle (20,5 GB) zählt gegen `--gpu-memory-utilization`
und muss mit `{"disk_offload":true}` ausgelagert werden; NVFP4-KV scheitert auf
SM12x, `--kv-cache-dtype fp8` ist der Ausweg; und **die Maschine friert bei
Speicherdruck ein, statt sauber OOM zu melden** — 0,62–0,68 Auslastung plus
ein externer Memguard, der unter 6 GB frei den Cache leert und unter 10 GB den
Server beendet.

---

## 9. Reproduzieren

```bash
# 1. llama.cpp bauen (die Units erwarten ~/llama-qwen4)
git clone https://github.com/ggml-org/llama.cpp llama-qwen4 && cd llama-qwen4
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121 -DCMAKE_BUILD_TYPE=Release
cmake --build build -j20

# 2. Modell laden (2 Shards + Vision)
#    aus dem Qwen4-35B-A3B-Repo, Ordner UD-Q8_K_XL, plus mmproj-F16.gguf
#    Für DFlash2: RadixArk/Qwen4-35B-A3B-Dflash2 holen (Apache-2.0, 0,8 GB BF16),
#    mit convert_hf_to_gguf.py konvertieren (Arch `dflash`) und mit
#    llama-quantize auf Q8_0 quantisieren.
#    Erwarteter Pfad: ~/models/qwen4-dflash2/dflash2-Q8_0.gguf

# 3. Eine Unit anlegen: MTP für Prosa, DFlash2 für Code
mkdir -p ~/.config/systemd/user
cp qwen4-llama.service ~/.config/systemd/user/            # oder:
cp qwen4-llama-dflash2.service ~/.config/systemd/user/
# Pfade in der Unit anpassen, dann (eine wählen):
systemctl --user daemon-reload
systemctl --user enable --now qwen4-llama
# systemctl --user enable --now qwen4-llama-dflash2

# 4. Prüfen
curl -s localhost:8000/v1/models
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"Sag nur: ok"}],"max_tokens":8}'
```

### Messen statt glauben

`bench_step.py` erzeugt die Durchsatz- und Prefill-Zahlen oben — ein Schritt pro
Aufruf. Die Drafter-Tabelle aus §5 kommt aus `bench_drafter.py`.

```bash
python3 bench_step.py decode      # ein Strom, 300 Token
python3 bench_step.py prefill8    # 8k Prompt, kalt
python3 bench_step.py prefill33
python3 bench_step.py prefill86
python3 bench_step.py cache       # Prefix-Cache A/B
```

`bench_drafter.py` erzeugt die Tabelle aus §5. Ein Prompt pro Aufruf; zwischen
den Konfigurationen den Server neu starten, damit der Vergleich sauber ist:

```bash
python3 bench_drafter.py code     # 400 Token, temperature 0
python3 bench_drafter.py prose
```

Jeder Schritt wartet zuerst, bis der Server `requests_processing 0` meldet —
eine Messung kollidiert also nie mit echter Arbeit. Die Prefill-Prompts tragen
einen Zufalls-Nonce, damit sie garantiert kalt sind. Alle Läufe mit
`temperature=0`. Bei `bench_step.py` den Server zwischen den Schritten laufen
lassen (ein Neustart leert den Prefix-Cache). Bei `bench_drafter.py` pro
Konfiguration einmal neu starten: dieser Vergleich gilt zwischen Konfigurationen,
nicht zwischen Aufrufen. Zwischen den Schritten Pause lassen und nicht parallel
feuern.

![Die Messläufe, einzeln nacheinander](docs/img/terminal.png)

---

## 10. Was wir bewusst nicht machen

| Idee | Warum nicht |
|---|---|
| `--spec-draft-n-max 2` | gemessen langsamer als 1 |
| DFlash2-Drafter bei n=2/3, `p_min 0` | das ist ein Drittel des Blocks; 16–26 % Acceptance, Code +9 %, Prosa −23 %. Volle Breite `n_max 7` + `p_min 0,4` gewinnt auf Code — siehe §5 |
| DFlash2 für Prosa | −17 % gegenüber MTP; dort MTP nehmen |
| batch 8192 / ubatch 4096 | +2 % Durchsatz für +9 GB RAM |
| 1M Kontext | 393k reichen für zwei Sessions; mehr kostet nur Pool |
| NVFP4 | keine Qualitätsbelege, Gewichte verändert |

---

## 11. Was hier nicht belegt ist

Ehrlichkeit gehört in ein Rezept:

1. **Die vLLM-Zahlen sind von fremder Hardware.** Gleiches Gerät, gleiches
   Modell, andere Prompts. Der 9,6k-TTFT ist gemessen; die tok/s-Zahl ist diese
   Messung geteilt durch die Prompt-Länge.
2. **Der Prefix-Cache-Fix ist ausgerollt, aber noch nicht im Dauerbetrieb
   beobachtet.** Die Mechanik ist bewiesen (48.587 → 383 Token im Labor). Der
   Proxy entfernte bei der Verdichtung die Werkzeugschemata, was den Systemblock
   änderte und einen Kaltstart erzwang — die letzten vier Verdichtungen liefen
   kalt (38,7 s für 63k Token). Die Tools zu behalten ist der Fix, und er läuft
   jetzt; die nächste echte Verdichtung muss ihn beweisen, indem sie in wenigen
   Sekunden statt ~39 s fertig wird.
3. **Die 15 % Prefill-Auslastung sind eine Rechnung**, keine Profiler-Aufnahme.
   Die Tensorgrößen stammen aus dem GGUF, die Bandbreite aus dem Datenblatt.
4. **MTP-Acceptance schwankt stark**: über 263 Messungen Median 85 %, aber
   p10 59 % und p90 95 %. In unseren eigenen Benchmarks sind es 97 % auf Code und
   69 % auf Prosa — genau deshalb hilft DFlash2 dem einen und schadet dem
   anderen. Belastbar als Zusammenfassung bleibt der Mittelwert von 1,88 Token
   pro Vorwärtspass.
5. **Die Basalt-Zahlen sind nicht Qwen4.** Sie gelten für Qwen3.8-Flash-Next —
   die Architektur, auf der Qwen4 aufbaut — auf einem Community-Arm-Port mit
   eigenem Pack-Format. Nah genug, um interessant zu sein; nicht nah genug, um
   sie als Leistung dieses Modells zu zitieren.

---

## 12. Quellen

- llama.cpp — https://github.com/ggml-org/llama.cpp (Commit `1579b02`)
- Qwen4-35B-A3B GGUF (Unsloth Dynamic Q8_K_XL)
- Referenz-Rezept vLLM FP8/NVFP4 auf GB10: https://github.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark
- vLLM Tag-0-Support und Architekturhinweise: https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b
- N-Gram-Tabelle, Page-Cache und Row-Lookup: https://importstatic.com/ai/qwen4-35b-a3b-engram-ssd-memory
- Basalt-Engine: https://github.com/jesdga95/basalt — GB10-Port und Messungen: https://github.com/dingzhao100/basalt-arm-sm121-dgxspark
- DFlash mit `p_min` auf GB10 (llama.cpp): https://github.com/phuongncn/qwen3.6-27b-speedhack-gx10-dgx-spark
- DFlash2-Drafter (Apache-2.0): https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2
- NVIDIA DGX Spark / GB10 Datenblatt (273 GB/s, 128 GB unified)

---

*Alle Messungen auf einer DGX Spark GB10, Ubuntu 24.04.5, llama.cpp 1.1.1-dev,
Dezember 2026. Kein Hersteller hat dieses Dokument bezahlt oder geprüft.*
