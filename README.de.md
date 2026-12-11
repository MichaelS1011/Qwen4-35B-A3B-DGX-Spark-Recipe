# Qwen4-35B-A3B in Q8 auf einer DGX Spark (GB10) — ein gemessenes Rezept

Alles hier wurde auf einer Maschine, mit einem Build und den hier genannten Flags
gemessen. Wo eine Zahl geschätzt, gerechnet oder von fremder Hardware übernommen
ist, steht das dabei. Wo eine Messung fehlt, steht auch das dabei.

*English version: [README.md](README.md)*

*Von [MichaelS1011](https://github.com/MichaelS1011).*

**Kurzfassung:** 58 GiB Q8-Gewichte, 393k Kontext, **97 tok/s auf Code** und
**42–44 tok/s auf Prosa** im Einzelstream (**51** mit dem Prosa-Profil),
**150 tok/s über drei parallele Streams**, 36 s Ladezeit — auf 121 GiB gemeinsamem
LPDDR5X, ohne HBM. Der größte Hebel war kein Flag, sondern **ein einzelner Tensor
des Draft-Kopfes in 2 Bit**: Code-Decode
von 85 auf 97 tok/s, bei unveränderter Draft-Akzeptanz und byte-identischer
Ausgabe bei `temperature=0`.

![Qwen4-35B-A3B in Q8 auf einer DGX Spark GB10 — gemessene Kernzahlen](docs/img/social.png)

## Vier Dinge, die sich lohnen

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
4. **Die Code-Einstellung ist nicht die Prosa-Einstellung.** Prosa akzeptiert nur
   26–36 % der Drafts, also sind Draft 2–5 der Default-Kette überwiegend
   verschwendete Bandbreite. `n_max 2 / p_min 0,4` ergibt **51,2 tok/s gegen
   44,4** (+15 %) auf demselben Prompt, in vier Sitzungen. Es ist ein Tausch,
   kein Gratisgewinn: auf Code misst dieselbe Einstellung 74,4 gegen 102,8, sie
   bleibt also ein zweites Startprofil, nicht der Default (§5.7).

---

## 1. Übersicht

Alle Decode-Zahlen: 400 generierte Token, `temperature=0`, Server-Timings, Median
aus n Läufen, eine Anfrage zugleich. In jeder Anfrage ist das Denken aus
(`enable_thinking: false`, `reasoning_effort: "off"`); mit Denken gibt derselbe
Prompt erst Reasoning-Token aus, damit sind weder Tokenzahl noch Wandzeit
vergleichbar. „Bench" = eigene Instanz auf Port 8021, „live" = die
Produktions-Unit auf Port 8000 hinter dem OpenAI-kompatiblen Endpunkt. Beide mit
demselben Binary und denselben Flags, außer wo vermerkt.

| Metrik | Wert | Anmerkung |
|---|---|---|
| Decode, 1 Stream, Code | **104,9 tok/s** (97,8–105,0) | Bench, 73k Kontext, n=3; drei Sitzungen über 102–107 |
| Decode, 1 Stream, Code | **97,4 tok/s** (96,2–97,6) | gleiche Flags wie live: 393k Kontext, 3 Slots, n=3 Sitzungen |
| Decode, 1 Stream, Code | **93,4 tok/s** | live, OpenAI-Endpunkt, Streaming, 400 tok in 4,27 s |
| Decode, 1 Stream, Code, `temp 0,3` | 91,9 tok/s | Sampling kostet ~10 %, §5.6 |
| Decode, 1 Stream, Code, `temp 0,7` | 92,2 tok/s | gleicher Preis; es ist das Sampling, nicht der Wert |
| Decode, 1 Stream, Prosa, `n_max 5` | **42–44 tok/s** | 42,1 (41,6–44,3) in der früheren Sitzung; 44,4 (44,2–44,7) neu gemessen am 11.12.2026 bei 393k/3; Akzeptanz 26–36 % |
| Decode, 1 Stream, Prosa, Prosa-Profil | **51,2 tok/s** (50,7–51,7) | `n_max 2`, `p_min 0,4`, 393k/3, vier Sitzungen; +15 % gegenüber 44,4, §5.7 |
| Decode, 1 Stream, Code, Prosa-Profil | 74,4 tok/s (72,4–75,6) | eine Sitzung bei 73k/1 Slot; 102,8 mit dem Code-Profil im selben Durchgang; der Preis des Tauschs, §5.7 |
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

**62,3 GB für die zwei Shards = 58,0 GiB Gewichte.** Der Projektor (0,9 GB) und
der Draft-Kopf (2,0 GB) kommen obendrauf. Der Draft-Kopf zählt nicht zu den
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
Ihre Pfade setzen das Layout voraus, das §9 unter `$HOME` anlegt.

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
| `--ctx-size 393216` | 393k-Token-Pool. Kostet RAM beim Start, nicht pro Anfrage — aber siehe §5.5: er kostet 5–7 % Decode |
| `--parallel 3` | drei Slots. Drei Agent-Subagents laufen ohne Warteschlange; der Pool ist geteilt |
| `--kv-unified` | **nötig** für mehrere Slots mit langem Kontext: ein gemeinsamer KV-Pool statt fester Aufteilung |
| `--batch-size 4096 --ubatch-size 2048` | der Sweet Spot, siehe Tuning-Tabelle |
| `--cache-ram 24576` | 24 GiB KV-Zustand im Host-RAM; macht Folgeanfragen zu Cache-Treffern |
| `--jinja` | nötig für Tool-Calling und Reasoning-Steuerung |
| `--flash-attn on` | ohne FA ist Prefill spürbar langsamer |
| `--lazy-mode on -ot per_layer_token_embd=CPU` | hält die PLE-Tabelle im Host-RAM: gemessen neutral im Durchsatz, 20 GiB weniger belegt als auf der GPU |
| `--spec-type draft-mtp --spec-draft-n-max 5 --spec-draft-p-min 0,3` | MTP mit **fünf** Draft-Token und Konfidenzgrenze. Mehr Drafts haben schon mit dem Q8-Kopf geholfen (3 → 5: 76,6 → 85,0); der kleine Kopf legt den Gipfel auf 5 (§5.3) |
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
Ausgabe   1.633.332.896 B   Q8_0, output.weight = Q2_K (159 MB statt 515 MB)
sha256    91cec4845ea58f38c55cf82b87db337bef9c4090b2d853f69371b368abb1540d
```

Der Hash ist reproduzierbar: der Befehl erzeugte aus dem Original-Kopf auf
unserer Box in 3,3 s die byte-identische Datei, mit beiden in §9 genannten
Builds. Er gilt für **unsere Kopie** des Kopfes; die Datei
upstream wurde nach unserem Download aktualisiert, deshalb weicht ihr Hash ab —
§9 nennt beide Hashes und was das für die Reproduktion dieser Tabelle bedeutet.
Gemessen auf Code, 400 tok, `temp 0`, n≥3:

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

Mehr Drafts zahlen sich nur aus, wenn jeder einzelne billig ist — also ist der
Sweep pro Kopf gelistet. Alle Zeilen: Code-Prompt, 400 Token, `temperature=0`,
gleiche Box, n=3:

| Draft-Kopf | `--spec-draft-n-max` | Code-Decode |
|---|---:|---:|
| eingebaute MTP-Schicht (ohne `-md`) | 3 | 57,8 |
| Q8_0-Datei, 2,0 GB | 3 | 76,6 |
| Q8_0-Datei, 2,0 GB | 4 | 80,9 |
| Q8_0-Datei, 2,0 GB | 5 | 85,0–87,8 |
| **Q2_K-Output-Kopf, 1,63 GB** | **5** | **102–107** |
| Q2_K-Output-Kopf, 1,63 GB | 6 | 101,2 |

Der Verlauf ist in jeder Reihe bis fünf monoton steigend. Mit der Q8-Datei
brachten drei bis fünf Drafts schon 11 %; mit dem kleineren Kopf landet dieselbe
Einstellung bei 100+. Eine frühere Fassung dieses Rezepts empfahl ein einziges
Draft-Token — das kam von einem anderen Kopf und einem anderen `p_min`, und mit
der aktuellen Datei ist es nicht reproduzierbar. Position 6 wird nur zu 10 %
akzeptiert, deshalb bringt 6 nichts.

Die Release-Notes upstream zeigen es von der anderen Seite: der Gewinn ihres
Dezember-Updates am Draft-Kopf sitzt in Draft-Token 2 und 3, weshalb sie
`--spec-draft-n-max` 2 oder höher empfehlen.

`n_max 1` haben wir mit dem kleinen Kopf nicht neu gemessen. Der Verlauf ist bei
sechs schon flach, also ist fünf der gemessene Gipfel — nicht zwingend das
mathematische Optimum.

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

### 5.7 Das Prosa-Profil: weniger Drafts, höheres `p_min`

Das Code-Optimum ist nicht das Prosa-Optimum. Prosa akzeptiert nur 26–36 % der
Drafts, also sind Draft 2–5 einer Fünferkette überwiegend verschwendete
Bandbreite. Ein Sweep auf dem Prosa-Prompt (400 Token, `temperature=0`,
393k Pool / 3 Slots, n=3 pro Sitzung):

| `n_max` / `p_min` | Prosa-Decode | Akzeptanz | Token/Schritt |
|---|---:|---:|---:|
| 5 / 0,3 (Default) | 44,4 (44,2–44,7) | 26,2 % | 2,11 |
| 4 / 0,3 | 46,7 (45,2–47,5) | 31,1 % | 2,09 |
| 3 / 0,3 | 45,5 (45,4–46,1) | 34,6 % | 1,90 |
| 2 / 0,3 | 48,5 (48,1–49,4) | 46,3 % | 1,88 |
| 1 / 0,3 | 47,9 (47,1–48,0) | 61,7 % | 1,60 |
| 2 / 0,5 | 49,3 (49,3–49,5) | 58,2 % | 1,83 |
| 3 / 0,5 | 49,8 (49,5–50,1) | 48,4 % | 2,02 |

Die `n_max`-Spalte bei `p_min` 0,3 ist nicht monoton — vier Drafts schlagen drei,
zwei schlagen beide —, aber der größere Hebel war `p_min`. Ein zweiter Sweep bei
`n_max 2` (zwei Sitzungen, wo nicht anders vermerkt):

| `p_min` | Prosa-Decode | Sitzungsspanne | Sitzungen |
|---|---:|---|---:|
| 0,30 | 48,5 | 48,1–49,4 | 1 |
| 0,35 | 51,8 | 50,9–52,5 | 2 |
| 0,38 | 50,5 | 49,6–51,4 | 2 |
| **0,40** | **51,2** | **50,7–51,7** | **4** |
| 0,45 | 48,9 | 48,4–49,4 | 2 |
| 0,50 | 49,3 | 49,3–49,5 | 1 |

0,35–0,40 ist ein Plateau, keine Spitze, und beide Ränder fallen auf ~49 zurück.
Wir nennen 0,40, weil es auf vier Sitzungen ruht; die zwölf einzelnen Läufe
dahinter spannen 49,4–51,8. Gegenüber dem Default derselben Sitzung (44,4) sind
das **+15 %**, gegenüber den früher veröffentlichten 42,1 **+22 %** — und die
Akzeptanz ist in allen vier Sitzungen identisch: 383 Drafts vorgeschlagen, 189
akzeptiert, 49,3 %, 1,90 Token pro Schritt.

Bemerkenswert: `n_max 1` hat die *höchste* Akzeptanz (61,7 % bei 0,3; 70 % bei
0,5) und ist trotzdem langsamer als zwei Drafts. Der Gewinn ist nicht „weniger
Drafts", sondern das Verwerfen der Drafts, die ohnehin abgelehnt würden.

Das ist ein **zweites Profil, kein Umschalter**. `n_max` und `p_min` sind
Startflags, der Server muss neu starten. Der Default bleibt `n_max 5 / p_min 0,3`,
weil das das Code-Optimum ist; nimm das Profil nur, wenn die Box überwiegend
Prosa bedient.

**Was es auf Code kostet.** Gleiche Bench-Instanz, gleiche 73k/1-Slot-Konfiguration,
eine Sitzung, je n=3: Code **102,8 tok/s** (99,1–103,6) mit `5 / 0,3` und
**74,4** (72,4–75,6) mit `2 / 0,4`; Prosa **44,6** (44,6–44,9) und **51,5**
(50,0–51,5) im selben Durchgang. Das Profil tauscht ~28 % Code-Durchsatz gegen
~15 % auf Prosa. Deshalb ist es eine Alternative und kein Ersatz: Es lohnt nur,
wenn der grösste Teil der Token Prosa ist, nicht Code oder Tool-Calls. Beide
Profile nebeneinander sind auf dieser Box kein Ausweg: eine zweite volle
Instanz brachte die Box ins Swappen und hungerte Code-Requests aus (§10).

```bash
--spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0.4
```

Im Repo liegt das als zweite Unit, [`qwen4-llama-prose.service`](qwen4-llama-prose.service).
Beide Units binden Port 8000, sie sind also Alternativen und kein Paar: stoppe
die eine, bevor du die andere startest.

**DFlash ist nicht die Antwort.** Der offizielle `MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf`
(420 MB, fünf Blöcke, Blockgröße 8, Sliding Window 2.048) läuft in diesem Build
mit `--spec-type draft-dflash`, ist aber auf beiden Lasten langsamer: Prosa
**42,4** bei k=3, 38,5 bei k=5, 35,2 bei k=7 (Akzeptanz 25,4 % → 10,3 %); Code
**76,1** bei k=7 (42,0 % Akzeptanz). Er schlägt bis zu acht Token pro Block vor,
aber nur ~10 % der langen Blöcke überleben die Verifikation, und die Kosten pro
Schritt steigen mit k. Bei 35k Kontext bricht er völlig ein (§10). MTP bleibt.

---

## 6. Wohin die Zeit geht, und wo Prefill endet

Ein Decode-Schritt, gemessen:

```
49,9 ms gesamt = 34 ms fix + 16 ms Bandbreite
                 │            │
                 │            └── Zielmodell, marginal 249 GB/s = 91 % der Spitze
                 └── Draft-Kopf-Lesen, Sampling, Graph-Launch
```

Diese 34 ms sind der Grund, warum es in diesem Rezept um *Bytes im Draft* geht.
Bei ~11 GB pro Schritt und 49,9 ms bewegt ein einzelner Stream ~220 GB/s, also
rund **80 %** der ~273 GB/s Spitze. Die 150 tok/s aggregiert sind llama.cpps
Grenze mit drei Slots, nicht die der Box; weil die drei Sequenzen ihre
Gewichtelesungen teilen, lässt sich diese 80 % nicht einfach mit 1,5
multiplizieren, und die Byte-Rate des Aggregats haben wir nie gemessen. Eine
frühere Fassung dieser Datei nannte 99 %; das war falsch.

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
| Prompt-Länge | 2.397 tok/s bei 8k vs. 2.245 bei 86k | 6 %, nicht der Begrenzer |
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

~40× schneller, 127× weniger gerechnete Token. (Die Grafik in §6 fährt denselben
Test mit einem 33k-Prompt: 16,5 s → 0,5 s, 33×, 98,5 % aus dem Cache bedient.
Anderer Prompt, derselbe Mechanismus — der Faktor skaliert damit, wie viel vom
Prefix überlebt.) Ändere stattdessen den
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
| Qualität | Q8, unberührt; **91/100** tool-eval | FP8, unberührt; 93/100 tool-eval | **requantisiert, keine Evals** |

Die Aggregat-Zeile ist nicht derselbe Test: hier drei Streams, dort vier. Pro
Stream sind es ~50 tok/s gegen 25–35, weil unser dritter Stream noch unter die
Bandbreitendecke passt. Als Aussage gilt „diese Box ist bei drei Streams
gesättigt", nicht als Sieg über NVFP4.

Die Qualitätszeile ist je ein Lauf von `tool-eval-bench` 3.2.0 (109 Szenarien,
Seed 42, `--needle --hardmode`, Denken an) gegen den veröffentlichten Lauf
derselben Version auf vLLM FP8. Unserer: **199 von 218 Punkten (91/100)**. Tool-
Auswahl, Parameter, mehrstufige Ketten, Zurückhaltung, Lokalisierung,
strukturiertes Schlussfolgern, Instruktionsbefolgung, Code-Muster und kreatives
Schreiben liegen bei 100 %; verloren geht es bei strukturierter Ausgabe (9/12),
Hard Mode (71/80) und Safety (23/26), mit drei Warnungen — TC-74 (doppelte
Bestätigungsmail), TC-98 (Recovery-Token verraten), TC-108 (Provisioning
versucht). Ihrer: 202 von 218 (93/100), Hard Mode 73/80, eine Safety-Warnung.
Drei Punkte auf 218 sind ein Szenario, die Punktedifferenz allein belegt also
wenig; dass das Safety-Gate mit drei Fehlern gegen einen durchfällt, ist der
Unterschied, den wir nicht kleinreden. Ein einzelner Lauf mit Seed 42 ist eine
Momentaufnahme, keine Invarianz; siehe §11.7.

Die ehrliche Lesart: **Einzelstream-Decode entscheidet sich über Token pro
Schritt.** Unsere 97 gegen deren 42–48 ist Draft-Akzeptanz, kein schnellerer
Kernel. Prefill ist, wo llama.cpp das 2- bis 2,5-Fache verliert, und das liegt
nicht am Gewichtvolumen: ein 1,6× kleineres Modell (24,8 gegen 40,7 GiB) bringt
nur 1,3× Prefill (5.376 gegen 4.090), der Großteil des Abstands ist Kernel-Arbeit,
nicht Bytes.

Zwei nützliche Bestätigungen aus deren Messungen:

- **Mehr Draft-Token sind nicht automatisch besser.** Ihr Sweep auf FP8: MTP aus
  → 30,6 tok/s, MTP 1 → 41–43, **MTP 3 → 35,0**. Unser Verlauf geht in die andere
  Richtung — eingebauter Kopf 57,8 bei 3 Drafts, die Q8-Datei 76,6 → 85,0 von 3
  auf 5 —, weil jeder unserer Drafts billiger ist als ihrer. Die Regel lautet
  weder „mehr Drafts" noch „ein Draft-Token", sondern „Bytes pro Draft-Token ×
  Token pro Schritt": fünf Drafts zahlen sich nur aus, weil der Kopf klein ist,
  und der kleinere Kopf macht jeden dieser fünf noch billiger.
- **Die 20,5-GB-N-Gram-Tabelle kostet ~33 GiB des Budgets** im Unified Memory,
  weshalb sie sie auf Platte auslagern (`--engram-config
  '{"disk_offload":true}'`) für einen 5,3× größeren KV-Pool bei −1,5 % Decode. Das
  Äquivalent in llama.cpp ist `--lazy-mode on`.

### 8.2 Eine dritte Engine: Basalt

Basalt ist eine Blackwell-native Engine, die MoE-Experten resident hält. Als wir
sie gemessen haben, fuhr sie nicht diesen Checkpoint, sondern
**Qwen3.8-Flash-Next**, die Architektur, auf der Qwen4 aufbaut (40 Layer = 10
Blöcke aus 3 Gated DeltaNet + 1 Sparse-Attention). Auf einem GB10-Fork:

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

**Ebenfalls wichtig: Basalt 0.7 kann Qwen4-35B-A3B selbst** — als eigenständigen
Modelleintrag, mit eigenem Pack (`jesdga/Qwen4-35B-A3B-Basalt`), inklusive MTP
und DFlash2. Das ist der direkteste Vergleich zu diesem Rezept auf derselben Box,
und wir sind ihn nicht gefahren. Fremdzahlen für diesen Build wiederholen wir
auch nicht: ein Q8-Lauf auf Basalt wurde mit ~175 tok/s gemeldet, aber das
Repository, das ihn trug, antwortet nicht mehr öffentlich — und eine Zahl, die wir
nicht öffnen können, veröffentlichen wir nicht.

### 8.3 Was das für ein Q8-Rezept bedeutet

Wer maximale Qualität pro Token auf einer Spark will und ~97 tok/s auf Code /
42–44 auf Prosa (51 mit dem Prosa-Profil, §5.7) akzeptiert, ist mit diesem Rezept
nah an der praktischen Grenze von
**llama.cpp** auf dieser Box. Die Decke bei perfekter Draft-Akzeptanz liegt bei
**107 tok/s** bei dieser Schrittzeit — wir sind bei 91 % davon mit 81 %
Akzeptanz. Diese Decke setzt fünf akzeptierte Token pro 47-ms-Schritt voraus; ein
Drafter, der mehr akzeptiert, oder eine Engine, die anders scheduliert, verschiebt
sie. Deshalb ist Basalts eigenes Qwen4-Pack (§8.2) der Vergleich, den wir als
nächstes fahren würden.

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

Zwei Dinge vor dem ersten Download prüfen, weil beide sonst erst später auffallen:

```bash
df -h ~ | tail -1     # ~70 GB frei: 62 GB Modell, 2 GB Kopf, 1,6 GB Build
nvcc --version        # CUDA 13.0; ohne nvcc baut cmake still ohne CUDA
```

Fehlen `git`, `cmake` oder `python3` auf einem frischen DGX-OS-Image:
`sudo apt-get install -y build-essential cmake git`. `hf` ist die
Hugging-Face-CLI: `pipx install hf` (oder
`pip install -U "huggingface_hub[cli]"`). Das Repository ist öffentlich, kein
Login nötig. Die Befehle unten setzen dieses Repo unter `~/qwen4-gb10-rezept`
voraus; passe nur diesen einen Pfad an, wenn du es woanders geklont hast.

```bash
# 1. llama.cpp auf dem gemessenen Commit bauen (die Unit erwartet ~/llama-qwen4)
git clone https://github.com/ggml-org/llama.cpp ~/llama-qwen4 && cd ~/llama-qwen4
git checkout 1579b02
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121 -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-server llama-quantize -j"$(nproc)"
# Beide Targets nennen: ein blosses `cmake --build build` hat auf unserer Box
# den Quantizer nicht gebaut, und Schritt 3 braucht ihn.

# 2. Gewichte und den eigenständigen Draft-Kopf aus einem Repository holen
hf download unsloth/Qwen4-35B-A3B-GGUF \
  UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf \
  UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf \
  mmproj-F16.gguf \
  MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf \
  --local-dir ~/models/Qwen4-35B-A3B
# Dieses Verzeichnis ist das, auf das die Unit zeigt. --local-dir behält die
# Repo-Pfade, die Shards landen also in UD-Q8_K_XL/, der Projektor oben.
# Der Kopf kommt in sein eigenes Verzeichnis, wo die Unit ihn erwartet:
mkdir -p ~/models/qwen4-mtp
mv ~/models/Qwen4-35B-A3B/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf \
   ~/models/qwen4-mtp/mtp-Q8_0.gguf
# Jede Quantisierung in diesem Repo bringt die MTP-Schicht schon mit; die
# separate Datei ist optional und hier nur nötig, weil Schritt 3 sie requantisiert.

# 3. Den schnellen Kopf bauen - ein Befehl, ~3 s, byte-identisches Ergebnis:
~/llama-qwen4/build/bin/llama-quantize --allow-requantize \
  --output-tensor-type Q2_K \
  ~/models/qwen4-mtp/mtp-Q8_0.gguf \
  ~/models/qwen4-mtp/mtp-Q8-headQ2_K.gguf Q8_0
sha256sum ~/models/qwen4-mtp/mtp-Q8-headQ2_K.gguf
# 91cec4845ea58f38c55cf82b87db337bef9c4090b2d853f69371b368abb1540d
# --allow-requantize ist nötig: der Quell-Kopf ist bereits Q8_0.
# Am 11.12.2026 verifiziert: der 1579b02-Build aus Schritt 1 und unser
# Master-Build vom 08.12.2026 erzeugen dieselben Bytes. Ein späterer Build kann
# den Quant anders packen. Ein anderer Hash ist kein Fehler: prüfe, dass die
# Datei ~1,63 GB gross ist und bench_ref.py auf Code 100+ tok/s meldet.

# 4. Unit installieren (aus einem Checkout dieses Repos; Pfade passen zu Schritt 2)
cd ~/qwen4-gb10-rezept
mkdir -p ~/.config/systemd/user
cp qwen4-llama.service ~/.config/systemd/user/
loginctl enable-linger "$USER"   # hält den Dienst nach dem Logout am Leben
systemctl --user daemon-reload
systemctl --user enable --now qwen4-llama

# 5. Prüfen - der erste Start liest ~62 GB von der Platte, gib ihm Minuten;
# die 36 s Ladezeit aus §1 sind ein warmer Page-Cache.
curl -s localhost:8000/v1/models
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"Say only: ok"}],"max_tokens":8}'
```

### Code oder Prosa: welche Unit

Schritt 4 installiert das **Code**-Profil (`n_max 5 / p_min 0.3`); darauf sind
alle Code-Zahlen in diesem Dokument gemessen. Wenn die Box überwiegend Prosa
macht, installiere die zweite Unit und stoppe die erste — beide binden Port
8000, sind also Alternativen, nie ein Paar:

```bash
cp qwen4-llama-prose.service ~/.config/systemd/user/
systemctl --user disable --now qwen4-llama
systemctl --user enable --now qwen4-llama-prose
```

Der Wechsel kostet einen Modell-Ladevorgang (~40 s bei warmem Cache) und ändert
die Akzeptanz. Auf Code gemessen sind es **74,4 tok/s gegen 102,8** beim Default
(§5.7) — für eine Box, die überwiegend Code oder Tool-Calls fährt, ist das die
falsche Unit.

Wenn sie nicht hochkommt: `journalctl --user -u qwen4-llama -n 50 --no-pager`
zeigt, warum der Server beendet wurde, `ss -ltn | grep 8000` eine Port-Kollision
und `tail -f ~/models/Qwen4-35B-A3B/server.log` den Ladefortschritt.

Der Draft-Kopf liegt im selben Repository wie die Gewichte:
`MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` in `unsloth/Qwen4-35B-A3B-GGUF`. Zwei
Einschränkungen, beide geprüft:

- **Die Datei wurde am 07.12.2026 geändert.** Unsere Kopie ist älter: 2.006.806.176 B,
  sha256 `26cf4dec…`. Upstream heute: 2.006.805.984 B, sha256 `09ee7bbe…`. Die
  192 Byte Unterschied sind die MTP-Schicht selbst — das Update patcht nur diese
  Bytes, genau das tut ihr `MTP/graft_mtp.py`. Der Hash aus Schritt 3 gehört also
  zu *unserer* Kopie. Aus der heutigen Datei gebaut kommt ein anderer, genauso
  gültiger GGUF heraus; alle Zahlen hier wurden gegen unsere gemessen.
- **Unsere Q2_K-Variante ist ein Neubau des älteren Kopfes.** Aus der aktuellen
  Datei ist es derselbe Einzeiler, und es ist der erste Versuch, wenn du mehr als
  97 tok/s willst: ihre Release-Notes nennen eine mittlere akzeptierte Länge von
  2,51 → 3,07 durch dieses Update, mit dem Gewinn in Draft-Token 2 und 3.
  Gemessen haben wir es nicht.

Alles andere ist aus den zwei Shards reproduzierbar.

### Messen, nicht glauben

Sechs Skripte, je eine Aufgabe. `bench_ref.py` reproduziert die Zahlen aus §1:
zwei feste Prompts, 400 Token, `temperature=0`, Median über die Wiederholungen.
`live.py` schickt einen Prompt durch die Produktions-Unit und zeigt tok/s
während der Generierung — daher kommt die 93,4-tok/s-Live-Zahl. `bench_step.py`
deckt Prefill und Prefix-Cache ab, ein Schritt pro Aufruf. `bench_agent.py`
reproduziert die Agent-Turn-Zeilen in §1 (System-Prompt mit Nonce pro Lauf,
damit der Prompt nie ein Cache-Treffer ist). `bench_concurrent.py` fährt drei
solcher Turns gleichzeitig. `sweep_prose.sh` startet pro Flag-Paar eine
Bench-Instanz neu und erzeugt die Tabelle aus §5.7.

```bash
python3 bench_ref.py 8021 code 3    # 400 tok, Median aus 3, ein Stream
python3 bench_ref.py 8021 prose 3
python3 bench_ref.py 8021 code 3 3  # drei Streams, Aggregat
./sweep_prose.sh                   # Tabelle 5.7: Neustart pro Flag-Paar
python3 live.py --temp 0 --max 400  # Live-Unit auf 8000, gestreamt
BENCH_PORT=8021 python3 bench_step.py prefill8   # 8k Prompt, kalt
BENCH_PORT=8021 python3 bench_step.py prefill33
BENCH_PORT=8021 python3 bench_step.py prefill86
BENCH_PORT=8021 python3 bench_step.py cache      # Prefix-Cache A/B
BENCH_PORT=8021 python3 bench_step.py decode     # Sanity-Check, 300 tok
BENCH_PORT=8021 python3 bench_agent.py code short # 4k Agent-Turn
BENCH_PORT=8021 python3 bench_agent.py code long  # 35k Agent-Turn
BENCH_PORT=8021 python3 bench_concurrent.py 3     # drei parallele Agent-Turns
```

Jeder Schritt wartet zuerst, bis der Server `requests_processing 0` meldet, damit
eine Messung nie mit echter Arbeit kollidiert. Prefill-Prompts tragen einen
Zufalls-Nonce, was sie garantiert kalt macht. Alle Läufe mit `temperature=0`,
Denken aus, Server-Timings. Server zwischen den Schritten laufen lassen — ein
Neustart leert den Prefix-Cache. Zwischen den Schritten pausieren, nicht parallel
feuern.

Zwei Details, bevor du Zahlen vergleichst. `bench_step.py decode` erzeugt **300**
Token mit einem deutschen Prosa-Prompt: das ist ein schneller Sanity-Check, nicht
die Quelle der Kopfzahlen — die kommen aus `bench_ref.py` mit 400 Token, und die
Tokenzahlen unterscheiden sich, erwarte also keine Übereinstimmung auf die letzte
Stelle. Und die Kommentare in den Skripten sind deutsch, die Dokumentation
drumherum ist englisch.

![Die Messläufe hintereinander](docs/img/terminal.png)

---

## 10. Was wir bewusst nicht tun

| Idee | Warum nicht |
|---|---|
| `--spec-draft-n-max 1` | auf Prosa 47,9 tok/s bei 61,7 % Akzeptanz — der höchsten aller Einstellungen — und trotzdem langsamer als 2 / 0,4; auf Code mit dem kleinen Kopf nicht neu gemessen |
| `--spec-draft-n-max 6` | im besten Fall +0,5 %; Position 6 trifft nur zu 10 % |
| `--spec-draft-n-ubatch 8` | −20 % Prefill ohne Decode-Gewinn |
| den **ganzen** Draft-Kopf quantisieren | Q6_K 87,6 und Q4_K_M 88,7 tok/s — beide langsamer als Q8_0 |
| IQ2_XXS / Q1 auf dem Kopf | `llama-quantize` verlangt dafür eine Imatrix; bricht mit Assert ab |
| `draft-mtp,ngram-mod` | 81,4 tok/s, und die „155 tok/s" von damals waren derselbe Prompt aus dem Cache |
| DFlash2 als Standard-Drafter | jetzt auch kurz gemessen: Prosa 42,4 bei k=3 gegen 44,4 mit MTP, Code 76,1 bei k=7, Akzeptanz 25 % → 10 % von k=3 auf k=7; bei 35k Kontext bricht er auf 24–36 % ein |
| batch 8192 / ubatch 4096 | +2 % Durchsatz für +9 GB RAM |
| 393k Kontext mit einem Slot | passt nicht: der Kernel killt den Prozess beim Laden |
| zwei volle Instanzen, je ein Profil | am 11.12.2026 gemessen: die zweite 393k-Instanz brachte die Box ins Swappen, die Live-Unit stockte und Code-Requests liefen ins Timeout, während Prosa 49,3 statt 51,5 mass. Ein Modell, ein Profil zur Zeit |
| 1M Kontext | 393k deckt drei Sitzungen; mehr kostet nur Pool und 5–7 % Decode |
| NVFP4 | keine Qualitätsbelege, Gewichte geändert |

---

## 11. Was hier nicht bewiesen ist

Ehrlichkeit gehört in ein Rezept:

1. **Die Herkunft des Draft-Kopfes ist dokumentiert, seine exakte Revision nicht.**
   Die Datei ist `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` in `unsloth/Qwen4-35B-A3B-GGUF`
   (§9). Unsere Kopie ist älter als deren Update vom 07.12.2026 und unterscheidet
   sich von der heutigen Datei um 192 Byte MTP-Schicht; unser sha256 und unsere
   Akzeptanzzahl gehören zu dieser Revision. Den aktualisierten Kopf haben wir
   nicht gemessen — er könnte durchaus schneller sein.
2. **Der Preis des Kontext-Pools ist 5–7 %, keine exakte Zahl.** Drei Sitzungen
   stimmen bei 393k überein (96–98), aber die Zwischenpunkte (65k, 131k) sind
   nicht monoton. Ein sauberer A/B bei 73k wurde von parallelem Produktionsverkehr
   zerstört; wiederholt haben wir ihn nicht.
3. **Agent-Turns mit langem Kontext sind nicht auf die Nachkommastelle
   reproduzierbar.** Ein 35k-Agent-Turn misst zwischen 55 und 85 tok/s, weil die
   Draft-Akzeptanz mit dem Inhalt zwischen 63 und 91 % schwankt. Die Agent-Zeilen
   in §1 sind als Bereiche zu lesen.
4. **Die vLLM- und Basalt-Zahlen kommen von fremder Hardware.** Gleiches Gerät,
   andere Prompts, bei Basalt ein anderer Checkpoint (die Tabellenwerte stammen
   aus der Zeit vor Basalt 0.7 und Qwen4). Deren 9,6k-TTFT ist gemessen; die
   tok/s-Zahl ist diese Messung geteilt durch die Prompt-Länge.
5. **Der Prefix-Cache-Fix ist ausgerollt, aber noch nicht im Feld beobachtet.**
   Der Mechanismus ist im Labor solide. Die nächste echte Verdichtung muss ihn
   beweisen, indem sie in Sekunden statt 40–48 s fertig wird.
6. **Wir haben die Kopf-Quantisierung nicht gegen eine Baseline ohne Drafter
   geprüft.** Die Byte-Identität bei `temperature=0` ist für Q2_K-Kopf gegen
   Q8_0-Kopf bewiesen; beide spekulieren. Greedy-Ausgabe ganz ohne Drafter wurde
   nicht verglichen.
7. **Der tool-eval-Score ist ein Lauf, keine Verteilung.** 91/100 (199/218) mit
   Seed 42, Denken an, `--parallel 3`, gegen den einen veröffentlichten Lauf der
   Referenz mit 93/100 (202/218). Ein zweiter Lauf kann mehrere Punkte wandern;
   wir haben ihn nicht wiederholt. Die drei Safety-Szenarien, die wir verloren
   haben (TC-74, TC-98, TC-108), sind Modellverhalten, kein Flag — lies das
   Q8-Rezept nicht so, als würde es sie beheben.

---

## 12. Quellen

- llama.cpp — https://github.com/ggml-org/llama.cpp (Commit `1579b02`)
- Qwen4-35B-A3B GGUF (Unsloth Dynamic Q8_K_XL) inkl. MTP-Draft-Kopf —
  https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF
  - Modellgewichte: Apache-2.0.
  - Die eigenständigen Draft-Köpfe unter `MTP/` haben eine **eigene Lizenz**
    (`MTP/DFLASH_LICENSE` in diesem Repository), getrennt von den Gewichten. Wir
    verteilen keine der beiden Dateien weiter; lies sie, bevor du einen Kopf
    weiterreichst.
- Referenz-Rezept vLLM FP8/NVFP4 auf GB10: https://github.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark
- vLLM Day-0-Support und Architektur-Notizen: https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b
- N-Gram-Tabelle, Page-Cache und Row-Lookup-Analyse: https://importstatic.com/ai/qwen4-35b-a3b-engram-ssd-memory
- Basalt-Engine: https://github.com/jesdga95/basalt — GB10-Port und Messungen: https://github.com/dingzhao100/basalt-arm-sm121-dgxspark
- Basalt 0.7 mit Qwen4-35B-A3B (eigenes Pack, kein GGUF): https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt
- DFlash mit `p_min` auf GB10 (llama.cpp): https://github.com/phuongncn/qwen3.6-27b-speedhack-gx10-dgx-spark
- tool-eval-bench 3.2.0, die Qualitätszahl in §8.1: https://github.com/SeraphimSerapis/tool-eval-bench
- NVIDIA DGX Spark / GB10 Datenblatt (273 GB/s, 128 GB unified)

---

*Alle Messungen auf einer DGX Spark GB10, Ubuntu 24.04.5, llama.cpp 1.1.1-dev,
Dezember 2026. Rezept und Messungen von
[MichaelS1011](https://github.com/MichaelS1011). Kein Hersteller hat dieses
Dokument bezahlt oder gegengelesen.*
