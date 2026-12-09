# Qwen4-35B-A3B in Q8 auf einer DGX Spark (GB10) — ein gemessenes Rezept

Alles hier wurde auf einer Maschine, mit einem Build und den hier genannten Flags
gemessen. Wo eine Zahl geschätzt, gerechnet oder von fremder Hardware übernommen
ist, steht das dabei. Wo eine Messung fehlt, steht auch das dabei.

*English version: [README.md](README.md)*

*Von [MichaelS1011](https://github.com/MichaelS1011).*

**Kurzfassung:** 58 GiB Q8-Gewichte, 393k Kontext, **97 tok/s auf Code** und
**42 tok/s auf Prosa** im Einzelstream, **150 tok/s über drei parallele Streams**,
36 s Ladezeit — auf 121 GiB gemeinsamem LPDDR5X, ohne HBM. Der größte Hebel war
kein Flag, sondern **ein einzelner Tensor des Draft-Kopfes in 2 Bit**: Code-Decode
von 85 auf 97 tok/s, bei unveränderter Draft-Akzeptanz und byte-identischer
Ausgabe bei `temperature=0`.

![Qwen4-35B-A3B in Q8 auf einer DGX Spark GB10 — gemessene Kernzahlen](docs/img/hero.png)

## Drei Dinge, die sich lohnen

1. **Ein 2-Bit-Output-Kopf ist kostenlose Geschwindigkeit.** Der MTP-Draft-Kopf
   kommt als Q8_0 (2,0 GB). Den ganzen Kopf zu quantisieren kostet Akzeptanz und
   wird *langsamer*. Nur **`output.weight`** auf Q2_K zu senken (515 MB → 159 MB)
   hebt Code-Decode von 85,0 auf 97–107 tok/s, hält die Akzeptanz bei 81 % und
   liefert bei `temperature=0` byte-identische Ausgabe. Ein Tensor, kein
   Qualitätsverlust (§5).
2. **Decode ist latenzgebunden, nicht rein bandbreitengebunden.** 34 ms pro
   Schritt sind fix (Draft-Kopf, Sampling, Launch-Overhead); nur der Rest skaliert
   mit den Bytes. Deshalb bringt der kleinere Draft (2,0 → 1,6 GB) rund 14 %,
   während die doppelte Batch nur 2 % bringt (§5.4, §6).
3. **Ein angehängter Satz im System-Prompt kann 48 Sekunden kosten.** Er
   invalidiert llama.cpps KV-Cache ab Byte 0. Derselbe Text am Ende der letzten
   User-Nachricht hält den Cache warm und ist in 0,6 s fertig (§7.3).

---

## 1. Übersicht

Alle Decode-Zahlen: 400 generierte Token, `temperature=0`, Server-Timings, Median
aus n Läufen, eine Anfrage zugleich. „Bench" = eigene Instanz auf Port 8021,
„live" = die Produktions-Unit auf Port 8000 hinter dem OpenAI-kompatiblen
Endpunkt. Beide mit demselben Binary und denselben Flags, außer wo vermerkt.

| Metrik | Wert | Anmerkung |
|---|---|---|
| Decode, 1 Stream, Code | **104,9 tok/s** (97,8–105,0) | Bench, 73k Kontext, n=3; drei Sitzungen über 102–107 |
| Decode, 1 Stream, Code | **97,4 tok/s** (96,2–97,6) | gleiche Flags wie live: 393k Kontext, 3 Slots, n=3 Sitzungen |
| Decode, 1 Stream, Code | **93,4 tok/s** | live, OpenAI-Endpunkt, Streaming, 400 tok in 4,27 s |
| Decode, 1 Stream, Code, `temp 0,3` | 91,9 tok/s | Sampling kostet ~10 %, §5.6 |
| Decode, 1 Stream, Code, `temp 0,7` | 92,2 tok/s | gleicher Preis; es ist das Sampling, nicht der Wert |
| Decode, 1 Stream, Prosa | **42,1 tok/s** (41,6–44,3) | n=3; Akzeptanz nur 27–36 % |
| Decode, Agent-Turn, 4k Prompt | 93 tok/s | n=3, Akzeptanz 88 % |
| Decode, Agent-Turn, 35k Prompt | 55–85 tok/s | breite Streuung, Akzeptanz 63–91 %, §11.3 |
| Decode, 3 Streams | **150,0 tok/s** aggregiert (136,4–151,9) | n=4; 50 tok/s pro Stream |
| Token pro Vorwärtspass | 5,00 | bei 81,2 % Akzeptanz, 49,9 ms/Schritt |
| Draft-Kopf | 1.633.332.896 B | Q8_0 außer `output.weight` = Q2_K, sha256 `91cec484…` |
| Kontext | 393.216 Token, unified | ein gemeinsamer Pool über 3 Slots (je 131.072) |
| Prefill, 8k Prompt | **2.397 tok/s** | gemessen 04.12.2026, Box sonst idle; 2.245 bei 86k (§6) |
| Prefill, gleicher Prompt, zweite Instanz läuft | 1.500–1.800 tok/s | zwei Modelle auf einer Box; kein Flag-Effekt (§6) |
| Ladezeit | 36,1 s | warmer Page-Cache |
| Speicher | 62 GiB belegt, 58 GiB verfügbar | Gewichte per mmap (54 GiB Page-Cache) |
| Leistung / Temperatur | 36–65 W / 67 °C | 2.522 von 3.003 MHz |
| MTP-Akzeptanz, Code | 81,2 % | 394 Drafts, 320 akzeptiert, pro Prompt deterministisch |

Zwei Zahlen, die widersprüchlich aussehen und es nicht sind: **104,9** und
**97,4**. Beide sind dasselbe Rezept bei 400 Token. Der Unterschied ist der
Kontext-Pool — 73.728 gegen 393.216 — und er ist in beide Richtungen
reproduzierbar (§5.5). Wer mit kleinem Kontext fährt, bekommt die höhere Zahl.

---

## 2. Hardware und Software

| | |
|---|---|
| Gerät | NVIDIA DGX Spark, GB10 (Grace-Blackwell, aarch64) |
| Speicher | 121 GiB nutzbar, LPDDR5X, **273 GB/s**, kein HBM |
| CPU | 20 Arm-Kerne |
| OS | Ubuntu 24.04.5 LTS, Kernel 7.0.0-1025-nvidia |
| Treiber | 580.178.04 |
| CUDA | 13.0 |
| llama.cpp | `1.1.1-dev`, Commit `1579b02` (Laufzeit), Master-Build (Quantisierung) |
| Build | `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121 -DCMAKE_BUILD_TYPE=Release`, cmake 3.28.3 |

Die entscheidende Eigenschaft dieser Box ist das **Fehlen von HBM**. Die
273 GB/s sind der Engpass für alles, was pro Token Gewichte streamt — und der
Grund, warum dieses Modell nur mit MoE plus Speculative Decoding schnell wird.

---

## 3. Das Modell

`Qwen4-35B-A3B`, Unsloth Dynamic **UD-Q8_K_XL**, auf zwei Shards, dazu der
Vision-Projektor und der MTP-Draft-Kopf:

```
Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf   40,5 GB
Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf   21,8 GB
mmproj-F16.gguf                                 Vision-Projektor
mtp-Q8_0.gguf                                   2,0 GB  Original-Draft-Kopf
mtp-Q8-headQ2_K.gguf                            1,63 GB unsere Variante (§5.2)
```

**62,3 GB auf der Platte = 58,0 GiB Gewichte.** Der Draft-Kopf zählt nicht zu den
Q8-Gewichten: er wird nur vom Draft-Modell gelesen.

Metadaten aus dem GGUF:

| | |
|---|---|
| Layer | 41 |
| Experten | 256, **8 aktiv** pro Token |
| Embedding | 2048 |
| Attention-Köpfe | 16, KV-Köpfe 2 |
| Key/Value-Länge | 256 |
| Trainings-Kontext | 1.048.576 |
| `qwen4exp.attention.indexer.top_k` | **2048** |

41 = 40 Transformer-Blöcke (10 × [3 Gated DeltaNet + 1 Sparse Attention]) plus
der 1-Layer-MTP-Kopf. §5 und §8.2 zählen die 40 Blöcke.

### Warum Q8

Weil es die Qualitätsvariante ist und passt. Die Rechnung:

```
58,0 GiB Gewichte
− 20,3 GiB PLE-Tabelle   (pro Token indiziert, nicht gestreamt)
−  4,3 GiB dichte Teile
= 33,4 GiB Experten
```

Pro Token werden also gestreamt:

```
4,3 GiB (dicht) + 33,4 GiB × 8/256 (Experten) = 5,34 GiB  (= 5,74 GB)
```

Decode liegt nahe an diesem Budget: ein Schritt liest rund 11 GB — die dichten
Gewichte einmal, die Expertenscheibe für jeden verifizierten Token, den
Output-Kopf und den Draft-Kopf — in etwa 50 ms. Das sind **~230 GB/s von
273 GB/s Spitze** (§6 hat die gemessene Aufteilung). Prefill ist der
kernelgebundene Teil. Decode ist nah an der Speicherwand, deshalb ist der einzige
Hebel dort die Zahl der Token pro Schritt.

---

## 4. Die Kommandozeile

Die vollständige Unit steht in [`qwen4-llama.service`](qwen4-llama.service).

```
llama-server \
  -m .../UD-Q8_K_XL-00001-of-00002.gguf \
  --mmproj .../mmproj-F16.gguf \
  --alias Qwen4-35B-A3B \
  -ngl 99 \
  --ctx-size 393216 --parallel 3 --kv-unified \
  --batch-size 4096 --ubatch-size 2048 \
  --cache-ram 24576 \
  --jinja --flash-attn on \
  --lazy-mode on -ot per_layer_token_embd=CPU \
  --spec-type draft-mtp --spec-draft-n-max 5 \
  --spec-draft-p-min 0.3 \
  --model-draft .../mtp-Q8-headQ2_K.gguf \
  --threads 20 --host 0.0.0.0 --port 8000 --metrics
```

`--host 0.0.0.0` macht den Server von jeder Schnittstelle der Maschine aus
erreichbar, ohne Authentifizierung. Im vertrauenswürdigen Heimnetz ist das
vertretbar; wenn nicht, `--api-key` ergänzen (der Server weist Anfragen ohne Key
ab) oder an `127.0.0.1` binden und über einen Tunnel gehen.

Die Flag-Namen wurden mit `llama-server --help` bei Commit `1579b02` geprüft;
upstream benennt gelegentlich um, also die eigenen prüfen.

### Flag für Flag

| Flag | Warum |
|---|---|
| `-ngl 99` | alles auf die GPU; mit Unified Memory der einzig sinnvolle Wert |
| `--ctx-size 393216` | 393k-Token-Pool. Kostet RAM beim Start, nicht pro Anfrage — aber siehe §5.5: er kostet ~7 % Decode |
| `--parallel 3` | drei Slots. Drei Agent-Subagents laufen ohne Warteschlange; der Pool ist geteilt |
| `--kv-unified` | **nötig** für mehrere Slots mit langem Kontext: ein gemeinsamer KV-Pool statt fester Aufteilung |
| `--batch-size 4096 --ubatch-size 2048` | der Sweet Spot, siehe Tuning-Tabelle |
| `--cache-ram 24576` | 24 GiB KV-Zustand im Host-RAM; macht Folgeanfragen zu Cache-Treffern |
| `--jinja` | nötig für Tool-Calling und Reasoning-Steuerung |
| `--flash-attn on` | ohne FA ist Prefill spürbar langsamer |
| `--lazy-mode on -ot per_layer_token_embd=CPU` | hält die PLE-Tabelle im Host-RAM: gemessen neutral im Durchsatz, 20 GiB weniger belegt als auf der GPU |
| `--spec-type draft-mtp --spec-draft-n-max 5 --spec-draft-p-min 0,3` | MTP mit **fünf** Draft-Token und Konfidenzgrenze. Mit dem Original-Kopf war `n_max 1` optimal; der kleine Kopf verschiebt es auf 5 (§5.3) |
| `--model-draft .../mtp-Q8-headQ2_K.gguf` | unser requantisierter Kopf, 1,63 GB statt 2,0 GB (§5.2) |
| `--threads 20` | alle Kerne |

### Was das Tuning tatsächlich brachte

| Änderung | Prefill (8k) | Kaltstart 86k | RAM |
|---|---|---|---|
| Basis (131k Kontext, 1 Slot) | 1.728–1.742 tok/s | 66,9 s | — |
| **393k Kontext + `--kv-unified` + b4096/ub2048** | **2.397** | **38,6 s** | ~100 GB |
| `--parallel 2` → `3` | — | — | drei Agent-Streams ohne Warteschlange |
| zusätzlich b8192/ub4096 | +2 % im A/B | — | +9 GB → **verworfen** |

Diese Flags wurden als Gruppe geändert, einzeln isoliert haben wir sie nicht. Die
plausiblen Ursachen sind die Ubatch-Größe (mehr Token pro Kernel-Launch) und
`--kv-unified` (keine feste Aufteilung zwischen Slots); die Kontextgröße selbst
gehört nicht dazu, weil Prefill hier rechen- und nicht bandbreitengebunden ist
(§6). Der separate b8192/ub4096-Test stützt das: doppelt so groß brachte nur 2 %.

---

## 5. Speculative Decoding: ein Drafter, ein neu quantisierter Tensor

MTP (Multi-Token Prediction) ist im Modell eingebaut: das Modell sagt den nächsten
Token voraus, der Server verifiziert mehrere auf einmal. Dieser Abschnitt ist die
ganze Geschichte, wie wir von 85 auf 97 tok/s kamen, ohne ein einziges Gewicht des
Zielmodells anzufassen.

### 5.1 Warum der Draft-Kopf der Engpass war

Der MTP-Kopf kommt als eigene Q8_0-Datei (2,0 GB). Jeder Draft-Token liest das
volle `output.weight` dieses Kopfes — es wird nicht über die Draft-Positionen
gecacht (`qwen4exp.cpp:683-686`). Bei fünf Draft-Token pro Schritt sind das fünf
volle Lesezugriffe auf 515 MB. Auf einer 273-GB/s-Box ist das echte Zeit, und sie
liegt in dem Teil des Schritts, der nicht mit der Akzeptanz schrumpft.

Gemessene Aufteilung eines Schritts (49,9 ms, 5,00 Token pro Schritt):

```
fester Teil     34 ms   Draft-Kopf-Lesen, Sampling, Launch-Overhead
Bandbreitenteil 16 ms   Zielmodell, marginal 249 GB/s
```

Also: Bytes im *Draft-Kopf* reduzieren, nicht im Zielmodell.

### 5.2 Einen Tensor quantisieren

`llama-quantize` kann den Typ eines einzelnen Tensors überschreiben. Nur
`output.weight` auf Q2_K zu requantisieren, lässt alles andere auf Q8_0:

```bash
llama-quantize --allow-requantize \
  --output-tensor-type Q2_K \
  mtp-Q8_0.gguf mtp-Q8-headQ2_K.gguf Q8_0
```

```
Eingabe   2.006.806.176 B   Q8_0
Ausgabe   1.633.332.896 B   Q8_0, output.weight = Q2_K (159 MiB statt 515)
sha256    91cec4845ea58f38c55cf82b87db337bef9c4090b2d853f69371b368abb1540d
```

Der Hash ist reproduzierbar: der Befehl erzeugt aus dem Original-Kopf in 5,4 s
die byte-identische Datei. Gemessen auf Code, 400 tok, `temp 0`, n≥3:

| Draft-Kopf | Code-Decode | Akzeptanz | Token/Schritt |
|---|---:|---:|---:|
| Q8_0, alle Tensoren (`mtp-Q8_0.gguf`) | 85,0 tok/s | 80,6 % | 4,94 |
| Q4_K, nur `output.weight` | 93,2 | 79,3 % | — |
| Q3_K, nur `output.weight` | 92,1 | 77,5 % | — |
| **Q2_K, nur `output.weight`** | **102–107** (Median 103) | **81,2 %** | **5,00** |
| ganze Datei Q6_K | 87,6 | — | — |
| ganze Datei Q4_K_M | 88,7 | — | — |

Die letzten zwei Zeilen sind die Falle: den **ganzen** Kopf auf Q6_K oder Q4_K_M
zu quantisieren ist *langsamer* als das Original, weil diese Dateien Akzeptanz an
den Stellen verlieren, auf die es ankommt. Nur die Output-Matrix verträgt 2 Bit.

![Draft-Kopf-Varianten, Code-Decode, gleiche Prompts und Einstellungen](docs/img/headquant.png)

**Qualitätsprüfung.** Gleicher Prompt, `temperature=0`, Q8-Kopf gegen Q2_K-Kopf:

```
82e2c471f557ec61b5c8d4eb370c03be   1441 Byte
diff                                leer
```

Byte-identisch. Das Zielmodell ist unberührt; der Draft schlägt nur vor, und beim
greedy Decoding erzeugt der Verifizierer in beiden Fällen dieselben Token.

### 5.3 Wie viele Draft-Token

Das Optimum verschiebt sich mit dem Kopf, deshalb sind beide getrennt gelistet:

| Draft-Kopf | `--spec-draft-n-max` | Code-Decode |
|---|---:|---:|
| Q8_0, Original | 1 | 47–54 (ältere Läufe, 300 / 400 tok) |
| Q8_0, Original | 3 | 76,6 |
| Q8_0, Original | 5 | 85,0 |
| **Q2_K, nur output** | **5** | **102–107** |
| Q2_K, nur output | 6 | 101,2 |

Mit dem ursprünglichen 2,0-GB-Kopf war ein Draft-Token das Optimum und alles über
drei schlechter — daher stammt die ältere „n_max 1"-Notiz in unserer eigenen
Historie. Mit dem 1,63-GB-Kopf gewinnen fünf: die Bytes pro Draft-Token sind
gefallen, also kann sich der Schritt mehr davon leisten. Position 6 wird nur zu
10 % akzeptiert, deshalb bringt 6 nichts.

`n_max 1` haben wir mit dem kleinen Kopf nicht neu gemessen. Der Verlauf ist bis
fünf monoton und bei sechs schon flach, also ist fünf der gemessene Gipfel —
nicht zwingend das mathematische Optimum.

### 5.4 Verworfen: `--spec-draft-n-ubatch 8`

Decode lag innerhalb der Streuung (101,8 gegen 103,5), aber Prefill fiel
konsistent um 20 % (1.475 gegen 1.853 tok/s auf demselben Prompt) — das macht aus
19 s TTFT bei 35k ganze 24 s. Nicht wert.

### 5.5 Was der Kontext-Pool kostet

| Kontext / Slots | Code-Decode | Anmerkung |
|---|---:|---|
| 73.728 / 3 | **104,9** | ein sauberer Lauf, n=3 |
| 65.536 / 3 | 100,6 | |
| 131.072 / 3 | 98,0 | |
| 131.072 / 1 | 101,1 | Slot-Zahl macht keinen messbaren Unterschied |
| 393.216 / 3 | **97,4 / 97,6 / 96,2** | drei unabhängige Sitzungen |
| 393.216 / 1 | startet nicht | Kernel killt den Prozess — der KV-Pool passt nicht |

Ein großer Pool kostet also **5–7 %** Decode. Die Zwischenpunkte sind nicht
perfekt monoton (65k misst niedriger als 131k/1), ein Teil davon ist
Lauf-zu-Lauf-Streuung; die 393k-Zeile ist die einzige dreifach reproduzierte. Wer
393k nicht braucht, fährt mit 131k innerhalb der Streuung gleich schnell und hat
deutlich mehr Luft.

### 5.6 Sampling kostet 10 %, nicht 2 %

| `temperature` | Code | Prosa |
|---|---:|---:|
| 0,0 | **102–104** | 42–44 |
| 0,3 | 91,9 | 39,2 |
| 0,7 | 92,2 | ~39 |

Der Abfall passiert, sobald Sampling beginnt, und wird bei 0,7 nicht größer. Das
ist der Rejection-Sampling-Pfad: bei `temperature=0` wird ein abgelehnter Draft
einfach verworfen, beim Sampling muss neu gezogen werden. Wer eine Zahl für einen
Chat-Client nennt, nennt ~92, nicht 103.

---

## 6. Wohin die Zeit geht, und wo Prefill endet

Ein Decode-Schritt, gemessen:

```
49,9 ms gesamt = 34 ms fix + 16 ms Bandbreite
                 │            │
                 │            └── Zielmodell, marginal 249 GB/s = 91 % der Spitze
                 └── Draft-Kopf-Lesen, Sampling, Graph-Launch
```

Diese 34 ms sind der Grund, warum es in diesem Rezept um *Bytes im Draft* geht und
warum drei Streams 150 tok/s aggregiert erreichen (99 % der Spitzenbandbreite),
ein einzelner aber nicht.

Prefill ist eine andere Geschichte: llama.cpps MoE-Pfad startet eine kleine
Matrixmultiplikation pro Experte pro Layer, die Tensor-Kerne bleiben weitgehend
idle. vLLM fusioniert dieselbe Arbeit in einen Kernel und erreicht das ~1,9–2,5-
Fache (§8). Kein Flag, das wir probiert haben, hat Prefill weiter bewegt.

| Prompt | Prefill | Wandzeit |
|---|---:|---:|
| 8k | **2.397 tok/s** | 3,7 s für 7.225 Token |
| 33k | 2.324 tok/s | 14,4 s für 33.025 Token |
| 86k | 2.245 tok/s | 38,6 s für 86.025 Token |

Gemessen am 04.12.2026 mit einer Server-Instanz auf der Box. **Diese Zahlen
brauchen eine idle Box.** Läuft eine zweite llama-server-Instanz — unsere
Messinstanz neben der Live-Unit —, misst dieselbe Prompt-Klasse **1.500–1.800
tok/s**, und das ist kein Flag-Unterschied: beide Prozesse kopieren 58 GiB
Gewichte in den Gerätespeicher, der Page-Cache kann nicht beides halten, und jedes
Prefill liest neu von NVMe. Am 09.12.2026 konnten wir die Idle-Zahlen nicht
nachprüfen, weil die Maschine in Produktion war; die Draft-Kopf-Änderung kann
Prefill nicht beeinflussen, weil Speculative Decoding nur beim Decode läuft.

Per Messung ausgeschlossen:

| Verdacht | Messung | Ergebnis |
|---|---|---|
| Thermik / Leistung | 36–65 W, 67 °C, 2.522/3.003 MHz | nicht der Limiter |
| Kontextlänge | 49,5 tok/s bei 93k vs. 47,7 bei 1k | ~4 %, irrelevant |
| Kurze Prompts | Kosten pro Token steigen | Ubatch-Unterfüllung, erwartbar |

![Prefill-Durchsatz über Prompt-Länge und der Prefix-Cache-Effekt](docs/img/chart.png)

---

## 7. Client-Integration: was kein Benchmark verrät

Ein Agent-Client (bei uns Qoder) verhält sich völlig anders als ein Chatfenster.
Fünf Dinge müssen stimmen, sonst bleibt ein großer Teil der Leistung liegen.

### 7.1 Das Kontextfenster ehrlich setzen

Der Client verdichtet die Unterhaltung bei ~80 % seines eingestellten Fensters.
Bei 120k fasst er also bei **96k** zusammen — mitten in der Arbeit, mehrfach pro
Sitzung. Bei 200k verschiebt sich das auf ~160k. Das Fenster kostet **keinen**
zusätzlichen RAM, weil der KV-Pool beim Start ohnehin voll reserviert wird.

Mit `--parallel 3` auf dem 393k-Pool ist die ehrliche Obergrenze pro Stream
**131.072** (393.216 ÷ 3). Stell den Client darauf ein: dann laufen drei
Agent-Streams mit vollem Fenster, und ein vierter wartet, statt die anderen
auszuhungern.

### 7.2 Tool-Definitionen sind der größte Kostenblock, den du kontrollierst

Ein Agent-Prompt trägt allein 20–24k Token Tool-Schemata. Eine Auswertung unserer
eigenen Client-Logs fand **14 Tools, die nie oder fast nie benutzt werden**
(VideoGen, create_team_task, TaskCreate, NotebookEdit, ImageSearch, Monitor…).
Sie zu entfernen spart **5–5,6k Token pro Anfrage**, dauerhaft, ohne
Qualitätsverlust.

### 7.3 Der Prefix-Cache-Trick (der wichtige)

**Regel: nie zusätzliche Anweisungen in den System-Prompt. Ans Ende der letzten
User-Nachricht anhängen.**

Der Grund ist der KV-Cache. llama.cpp erkennt einen Prompt wieder, wenn sein
Anfang byte-identisch zu einem früheren ist. Auf dieser Maschine gemessen:

```
Anfrage A (kalt)                 48.587 Token → 24,3 s
Anfrage B (A + 383-Token-Tail)   48.970 Token →  0,6 s   (nur 383 neu gerechnet)
```

~40× schneller, 127× weniger gerechnete Token. Ändere stattdessen den
System-Prompt — auch nur um einen angehängten Satz — und der Cache ist ab Byte 0
ungültig, was eine vollständige Neuberechnung erzwingt. Bei einer echten
~88k-Verdichtung war das der Unterschied zwischen 0,6 s (Cache-Treffer) und
40–48 s (kalt).

Wenn du also eine Zusammenfassungs-Anweisung, eine Sprachregel oder eine
Formatvorgabe in einen Agent-Prompt injizierst, dann ans Ende:

```python
def append_rule(payload, rule):
    """Ans ENDE der letzten User-Nachricht - nicht in den System-Prompt.
    Sonst bricht das Präfix und llama.cpp rechnet die ganze Historie neu."""
    for m in reversed(payload.get("messages") or []):
        if m.get("role") != "user":
            continue
        if isinstance(m.get("content"), str):
            m["content"] = m["content"].rstrip() + rule
            return True
        if isinstance(m.get("content"), list):
            m["content"].append({"type": "text", "text": rule})
            return True
    return False
```

Dieselbe Falle gilt für Tool-Schemata: Qwen rendert sie in den System-Block. Sie
für eine Verdichtung wegzulassen spart 15k Token, bricht aber das Präfix und
kostet 40 s. **Sie zu behalten ist schneller als sie zu entfernen.**

### 7.4 Verdichten braucht kein Denken

Eine Verdichtung ist Zusammenfassung, kein Schlussfolgern. `enable_thinking=false`
plus ein hartes `max_tokens` macht aus minutenlangem Grübeln fünf Sekunden. Die
Qualität der Zusammenfassung ändert sich messbar nicht.

### 7.5 Reasoning-Blöcke nicht zurückspiegeln

Der Server warnt beim Start: *„chat template supports preserving reasoning, it is
enabled by default (may use more tokens, disable via `--no-reasoning-preserve`)"*.
In einer 20-Turn-Agent-Schleife heißt das: die Reasoning-Blöcke jeder früheren
Runde fahren in jeder Anfrage mit. Abschalten — per Server-Flag oder clientseitig
(`preserve_thinking=false`). Die Ersparnis haben wir nicht isoliert, aber sie
skaliert mit der Rundenzahl: es ist das angesammelte Denken der ganzen Sitzung,
nicht nur der aktuellen Runde.

---

## 8. Wie es sich vergleicht: vLLM, Basalt und was der Abstand wirklich ist

Alles in diesem Abschnitt kommt von **fremden Maschinen** — identische Hardware,
identisches Modell, wo angegeben. Es ist als Fremddaten markiert und nicht in
unsere eigenen Zahlen gemischt.

### 8.1 Dasselbe Modell, drei Laufzeiten

| | llama.cpp Q8 (hier) | vLLM FP8 | vLLM NVFP4 |
|---|---|---|---|
| Prefill, 8–9,6k Prompt | 2.397 tok/s @8k | ~4.090 | **~5.376** |
| Decode, 1 Stream | **97** | 42,2 | 48,1 |
| Decode, aggregiert | **150 @ 3 Streams** | 102,1 @ 4 | **140,9 @ 4** |
| TTFT, kalt ~9,6k Prompt | ~4,4 s | 2,36 s | **1,79 s** |
| KV-Pool | 393k, 3 Slots | 3,15 M Token | 3,58 M Token |
| Gewichte | 58,0 GiB | 40,7 GiB | 24,8 GiB |
| Frei-RAM am Tiefpunkt | 58 GB | 33 GB | 40 GB |
| Qualität | Q8, unberührt | FP8, unberührt | **requantisiert, keine Evals** |

Die Aggregat-Zeile ist nicht derselbe Test: hier drei Streams, dort vier. Pro
Stream sind es ~50 tok/s gegen 25–35, weil unser dritter Stream noch unter die
Bandbreitendecke passt. Als Aussage gilt „diese Box ist bei drei Streams
gesättigt", nicht als Sieg über NVFP4.

Die ehrliche Lesart: **Einzelstream-Decode entscheidet sich über Token pro
Schritt.** Unsere 97 gegen deren 42–48 ist Draft-Akzeptanz, kein schnellerer
Kernel. Prefill ist, wo llama.cpp das 2- bis 2,5-Fache verliert, und das liegt
nicht am Gewichtvolumen: ein 1,6× kleineres Modell (24,8 gegen 40,7 GiB) bringt
nur 1,3× Prefill (5.376 gegen 4.090), der Großteil des Abstands ist Kernel-Arbeit,
nicht Bytes.

Zwei nützliche Bestätigungen aus deren Messungen:

- **Mehr Draft-Token sind nicht automatisch besser.** Ihr Sweep: MTP aus →
  30,6 tok/s, MTP 1 → 41–43, **MTP 3 → 35,0**. Unser eigener Sweep stimmt dem bei
  der *ursprünglichen* Kopfgröße zu (`n_max 1` schlug 3 und 2). Was das Bild
  ändert, ist der kleinere Kopf: mit 1,63 GB gewinnt `n_max 5` um 14 %. Die Regel
  lautet nicht „ein Draft-Token", sondern „Bytes pro Draft-Token × Token pro
  Schritt".
- **Die 20,5-GB-N-Gram-Tabelle kostet ~33 GiB des Budgets** im Unified Memory,
  weshalb sie sie auf Platte auslagern (`--engram-config
  '{"disk_offload":true}'`) für einen 5,3× größeren KV-Pool bei −1,5 % Decode. Das
  Äquivalent in llama.cpp ist `--lazy-mode on`.

### 8.2 Eine dritte Engine: Basalt

Basalt ist eine Blackwell-native Engine, die MoE-Experten resident hält. Sie fährt
nicht diesen Checkpoint, sondern **Qwen3.8-Flash-Next**, die Architektur, auf der
Qwen4 aufbaut (40 Layer = 10 Blöcke aus 3 Gated DeltaNet + 1 Sparse-Attention).
Auf einem GB10-Fork:

| Workload, ein Stream | 8k Kontext | 262k Kontext |
|---|---|---|
| Chat | 59,8 tok/s | 58,5 |
| Code | 83,6 | 82,0 |
| Agent (Tool Calls) | 79,2 | 78,5 |

Ein zweiter Nutzer auf einer anderen GB10-Box meldet 77,6 Code / 60,5 Prosa /
99,9 langer Code bei ~74 % Spekulations-Akzeptanz. **Decode fällt von 8k auf 262k
kaum** — genau die Form, die ein Agent-Client braucht.

Als Richtung behandeln, nicht als Drop-in: es ist ein Fork eines Arm-Ports, nutzt
ein eigenes Packformat statt GGUF, und die Zahlen gelten für einen anderen (wenn
auch eng verwandten) Checkpoint. Der A/B desselben Autors gegen vLLM zeigt
umgekehrt vLLM vorn bei vier gleichzeitigen kurzen Ausgaben — „schneller" hängt
also von der Last ab.

### 8.3 Was das für ein Q8-Rezept bedeutet

Wer maximale Qualität pro Token auf einer Spark will und ~97 tok/s auf Code /
42 auf Prosa akzeptiert, ist mit diesem Rezept nah an der praktischen Grenze. Die
Decke bei perfekter Draft-Akzeptanz liegt bei **107 tok/s** bei dieser
Schrittzeit — wir sind bei 91 % davon mit 81 % Akzeptanz.

Wer Durchsatz will, dessen Hebel ist **Bytes pro Token**: NVFP4 hat 24,8 GiB
Gesamtgewichte gegen unsere 58 GiB, also rund 2,4 GB pro Vorwärtspass gegen unsere
5,74 GB. Das hebt den Durchsatz bei vier Streams und senkt die Prefill-Zeit um
~60 % (2,5× die tok/s). Das ist ein anderes Rezept mit einer anderen
Qualitätsaussage, und es sollte als solches gemessen werden.

Für ein Rezept, das „Q8 = die Qualitätsvariante" verspricht, wäre NVFP4 ein
Bruch: die Expertengewichte sind requantisiert, und es gibt keine
veröffentlichten Qualitäts-Evals für diese Variante.

Bekannte Fallen des vLLM-Pfads auf GB10 (aus der Referenz, hier nicht getestet):
die Engram-Tabelle (20,5 GB) zählt gegen `--gpu-memory-utilization` und muss mit
`{"disk_offload":true}` ausgelagert werden; NVFP4-KV-Cache scheitert auf SM12x,
Workaround ist `--kv-cache-dtype fp8`; und **die Maschine friert ein, statt sauber
zu scheitern** — 0,62–0,68 Utilization plus ein externer Speicherwächter, der
Caches unter 6 GB frei verwirft und den Server unter 10 GB killt.

---

## 9. Nachbauen

```bash
# 1. llama.cpp bauen (die Unit erwartet ~/llama-qwen4)
git clone https://github.com/ggml-org/llama.cpp llama-qwen4 && cd llama-qwen4
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121 -DCMAKE_BUILD_TYPE=Release
cmake --build build -j20

# 2. Modell holen (2 Shards + Vision-Projektor), Ordner UD-Q8_K_XL,
#    dazu mmproj-F16.gguf und den MTP-Draft-Kopf mtp-Q8_0.gguf (2,0 GB).

# 3. Den schnellen Kopf bauen - ein Befehl, 5 s, byte-identisches Ergebnis:
./build/bin/llama-quantize --allow-requantize \
  --output-tensor-type Q2_K \
  ~/models/qwen4-mtp/mtp-Q8_0.gguf \
  ~/models/qwen4-mtp/mtp-Q8-headQ2_K.gguf Q8_0
sha256sum ~/models/qwen4-mtp/mtp-Q8-headQ2_K.gguf
# 91cec4845ea58f38c55cf82b87db337bef9c4090b2d853f69371b368abb1540d
# --allow-requantize ist nötig: der Quell-Kopf ist bereits Q8_0.

# 4. Unit installieren
mkdir -p ~/.config/systemd/user
cp qwen4-llama.service ~/.config/systemd/user/
# Pfade darin anpassen, dann:
systemctl --user daemon-reload
systemctl --user enable --now qwen4-llama

# 5. Prüfen
curl -s localhost:8000/v1/models
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"Say only: ok"}],"max_tokens":8}'
```

Der Draft-Kopf ist die eine Datei, die dieses Rezept nicht aus den Zielgewichten
erzeugen kann: es ist ein eigener 2,0-GB-GGUF, der mit der von uns genutzten
Modellverteilung kommt. Wir haben seine Herkunft nicht dokumentiert — enthält
deine Verteilung ihn nicht, kann Schritt 3 nicht laufen. Alles andere ist aus den
zwei Shards reproduzierbar.

### Messen, nicht glauben

`bench_step.py` reproduziert die Durchsatz- und Prefill-Zahlen oben, ein Schritt
pro Aufruf. `bench_agent.py` reproduziert die Agent-Turn-Zeilen in §1 (System-
Prompt mit Nonce pro Lauf, damit der Prompt nie ein Cache-Treffer ist).

```bash
python3 bench_step.py decode      # Einzelstream, 300 Token
python3 bench_step.py prefill8    # 8k Prompt, kalt
python3 bench_step.py prefill33
python3 bench_step.py prefill86
python3 bench_step.py cache       # Prefix-Cache A/B
python3 bench_agent.py code short # 4k Agent-Turn
python3 bench_agent.py code long   # 35k Agent-Turn
python3 bench_concurrent.py 3      # drei parallele Agent-Turns
```

Jeder Schritt wartet zuerst, bis der Server `requests_processing 0` meldet, damit
eine Messung nie mit echter Arbeit kollidiert. Prefill-Prompts tragen einen
Zufalls-Nonce, was sie garantiert kalt macht. Alle Läufe mit `temperature=0`,
400 generierte Token, Server-Timings. Server zwischen den Schritten laufen lassen
— ein Neustart leert den Prefix-Cache. Zwischen den Schritten pausieren, nicht
parallel feuern.

![Die Messläufe hintereinander](docs/img/terminal.png)

---

## 10. Was wir bewusst nicht tun

| Idee | Warum nicht |
|---|---|
| `--spec-draft-n-max 1` | das alte Optimum, als der Kopf noch 2,0 GB groß war und pro Schritt fünfmal gelesen wurde. Mit dem 1,63-GB-Kopf ist 5 besser |
| `--spec-draft-n-max 6` | im besten Fall +0,5 %; Position 6 trifft nur zu 10 % |
| `--spec-draft-n-ubatch 8` | −20 % Prefill ohne Decode-Gewinn |
| den **ganzen** Draft-Kopf quantisieren | Q6_K 87,6 und Q4_K_M 88,7 tok/s — beide langsamer als Q8_0 |
| IQ2_XXS / Q1 auf dem Kopf | `llama-quantize` verlangt dafür eine Imatrix; bricht mit Assert ab |
| `draft-mtp,ngram-mod` | 81,4 tok/s, und die „155 tok/s" von damals waren derselbe Prompt aus dem Cache |
| DFlash2 als Standard-Drafter | bricht bei 35k Kontext ein: 24–36 % Akzeptanz |
| batch 8192 / ubatch 4096 | +2 % Durchsatz für +9 GB RAM |
| 393k Kontext mit einem Slot | passt nicht: der Kernel killt den Prozess beim Laden |
| 1M Kontext | 393k deckt drei Sitzungen; mehr kostet nur Pool und ~7 % Decode |
| NVFP4 | keine Qualitätsbelege, Gewichte geändert |

---

## 11. Was hier nicht bewiesen ist

Ehrlichkeit gehört in ein Rezept:

1. **Die Herkunft des Draft-Kopfes ist nicht dokumentiert.** Wir haben die Datei,
   ihre Größe und ihren Hash (§9), und wir können unsere Variante daraus
   byte-genau nachbauen — aber nicht das Original. Das ist die eine Lücke, die
   ein Leser nicht selbst schließen kann.
2. **Der Preis des Kontext-Pools ist 5–7 %, keine exakte Zahl.** Drei Sitzungen
   stimmen bei 393k überein (96–98), aber die Zwischenpunkte (65k, 131k) sind
   nicht monoton. Ein sauberer A/B bei 73k wurde von parallelem Produktionsverkehr
   zerstört; wiederholt haben wir ihn nicht.
3. **Agent-Turns mit langem Kontext sind nicht auf die Nachkommastelle
   reproduzierbar.** Ein 35k-Agent-Turn misst zwischen 55 und 85 tok/s, weil die
   Draft-Akzeptanz mit dem Inhalt zwischen 63 und 91 % schwankt. Die Agent-Zeilen
   in §1 sind als Bereiche zu lesen.
4. **Die vLLM- und Basalt-Zahlen kommen von fremder Hardware.** Gleiches Gerät,
   andere Prompts, bei Basalt ein anderer Checkpoint. Deren 9,6k-TTFT ist
   gemessen; die tok/s-Zahl ist diese Messung geteilt durch die Prompt-Länge.
5. **Der Prefix-Cache-Fix ist ausgerollt, aber noch nicht im Feld beobachtet.**
   Der Mechanismus ist im Labor solide. Die nächste echte Verdichtung muss ihn
   beweisen, indem sie in Sekunden statt ~39 s fertig wird.
6. **Wir haben die Kopf-Quantisierung nicht gegen eine Baseline ohne Drafter
   geprüft.** Die Byte-Identität bei `temperature=0` ist für Q2_K-Kopf gegen
   Q8_0-Kopf bewiesen; beide spekulieren. Greedy-Ausgabe ganz ohne Drafter wurde
   nicht verglichen.

---

## 12. Quellen

- llama.cpp — https://github.com/ggml-org/llama.cpp (Commit `1579b02`)
- Qwen4-35B-A3B GGUF (Unsloth Dynamic Q8_K_XL) inkl. MTP-Draft-Kopf
- Referenz-Rezept vLLM FP8/NVFP4 auf GB10: https://github.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark
- vLLM Day-0-Support und Architektur-Notizen: https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b
- N-Gram-Tabelle, Page-Cache und Row-Lookup-Analyse: https://importstatic.com/ai/qwen4-35b-a3b-engram-ssd-memory
- Basalt-Engine: https://github.com/jesdga95/basalt — GB10-Port und Messungen: https://github.com/dingzhao100/basalt-arm-sm121-dgxspark
- DFlash mit `p_min` auf GB10 (llama.cpp): https://github.com/phuongncn/qwen3.6-27b-speedhack-gx10-dgx-spark
- NVIDIA DGX Spark / GB10 Datenblatt (273 GB/s, 128 GB unified)

---

*Alle Messungen auf einer DGX Spark GB10, Ubuntu 24.04.5, llama.cpp 1.1.1-dev,
Dezember 2026. Rezept und Messungen von
[MichaelS1011](https://github.com/MichaelS1011). Kein Hersteller hat dieses
Dokument bezahlt oder gegengelesen.*
