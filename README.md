# Ladro di Modelli (Model Extraction Attack)

Simulazione in Python di un attacco di **estrazione di un modello di Machine Learning** (*Model Extraction Attack*): un algoritmo attaccante (**Ladro**) ricostruisce un **Clone** funzionante di un classificatore proprietario (**Vittima**) senza avere accesso né al dataset originale dei pazienti, né alle medie interne, né ai pesi matematici del modello, basandosi esclusivamente sulle risposte `0` / `1` ottenute interrogandolo come una scatola nera (*black-box*).

---

## Scenario Applicativo: Diagnostica Clinica (Heart Failure)

Il progetto simula il caso di una startup biomedicale che espone un servizio diagnostico proprietario addestrato sul dataset clinico **Heart Failure Clinical Records** (299 pazienti, 12 parametri medici, uscita binaria `0` = basso rischio / `1` = alto rischio):

- **La Vittima (`Vittima` + `ModelloSegreto`)**: incapsula in attributi privati il dataset reale, le medie segrete (usate per completare richieste con esami mancanti), uno scaler interno e una **Support Vector Machine (`SVC`)**. Valida i tipi di dato e i range fisiologici ed espone all'esterno il solo metodo `.predici(dizionario_paziente)`.
- **Il Ladro (`LadroDiModelli`)**:
  1. Sonda la Vittima per scoprire automaticamente tipi e intervalli validi `[min, max]` dei 12 parametri;
  2. Raccoglie batch adattivi di pazienti sintetici (`50 → 100 → 200`), bilanciando dinamicamente le classi `0` e `1` e concentrando le nuove domande attorno ai punti medi `(paziente_0 + paziente_1) / 2` sul confine (`0 ↔ 1`);
  3. Addestra cloni basati su **Reti Neurali (`MLPClassifier`)**, scartando i modelli che non battono la probabilità casuale o che danno risposte tutte uguali;
  4. Mette in gara a ogni sessione un **Comitato a gruppi casuali** ($\approx \sqrt{N}$ gruppi con secondo sfalcio), un **Modello Unico accumulato** e la versione precedente (**Rollback stile Git**) su un intero batch fresco mai visto in addestramento.

---

## Struttura del Progetto

| File | Ruolo |
| :--- | :--- |
| `main.py` | Coordinatore: inizializza la Vittima sul dataset locale, avvia l'attacco del Ladro, stampa i riepiloghi tabellati e lancia la comparazione finale. |
| `vittima.py` | Definisce `Vittima` e la classe annidata `ModelloSegreto` (validazione input, imputazione con medie segrete, `StandardScaler` e classificatore `SVC`). |
| `ladro.py` | Definisce `LadroDiModelli`, orchestrando il ciclo delle sessioni di attacco, l'adattamento dei batch, il versioning dei modelli e il test supplementare finale. |
| `sondaggio.py` | Funzioni per la scoperta dei limiti tramite errori (`try / except`), generazione punti casuali e punti medi sul confine `0 ↔ 1`, e scelta mirata degli input. |
| `cloni.py` | Definisce `CloneSingolo` (Rete Neurale), `ModelloComitato` (votazione pesata), il filtro di qualità 70/30 e la preparazione degli sfidanti per la gara. |
| `comparazione.py` | Classifica i 12 parametri per influenza, stampa il riepilogo finale in console e genera i grafici PNG in `output/run_N/`. |
| `heart_failure_clinical_records_dataset.csv` | Dataset clinico numerico (299 esempi, 12 feature + colonna target `DEATH_EVENT`). |
| `requirements.txt` | Elenco delle librerie Python richieste (`numpy`, `matplotlib`, `scikit-learn`). |

---

## Installazione ed Esecuzione

Aprire un terminale dentro la cartella `model-thief` ed eseguire:

### 1. Creazione e attivazione dell'ambiente virtuale

Su **Windows** (PowerShell / Prompt):
```powershell
python -m venv .venv
.venv\Scripts\activate
```

Su **Linux / Ubuntu (WSL) / macOS**:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Installazione delle librerie
```bash
python -m pip install -r requirements.txt
```

### 3. Avvio della simulazione completa
```bash
python main.py
```

---

## Output Generati

Al termine dell'esecuzione, `main.py` stampa a terminale il riepilogo completo della simulazione:
1. Seme casuale, numero di interrogazioni effettuate e riepilogo di tutte le sessioni di attacco;
2. Struttura del Modello Vincitore e dell'ultimo Comitato formato in gara;
3. Classifica di influenza dei 12 parametri clinici (dal `1°` al `12°`) ed esito dettagliato sul **batch fisso di validazione finale**.

Inoltre vengono salvati automaticamente in una nuova sottocartella dedicata `output/run_N/` (senza sovrascrivere le esecuzioni precedenti):
- `output/run_N/confronto_mappe_2d.png`: confronto sovrapposto dei confini decisionali tra Vittima e Clone sulle 3 coppie dei parametri continui più significativi (`1-2`, `1-3`, `2-3`);
- `output/run_N/curva_fedelta.png`: evoluzione della fedeltà al crescere del numero di interrogazioni effettuate.

---

## Nota di Trasparenza Tecnica

L'utilizzo di `StandardScaler` all'interno di `vittima.py` e `cloni.py` è stato introdotto su suggerimento di uno strumento AI di supporto (Gemini) per risolvere lo squilibrio numerico tra parametri su ordini di grandezza molto diversi (es. `platelets ~ 300.000` contro variabili binarie `0/1`), che altrimenti impediva la corretta convergenza della SVM con kernel RBF e delle Reti Neurali. Lo stesso vale per la fase finale di debugging, durante a quale, per limiti di tempo, si è preferito ricorrere ad un aiuto per completare il progetto in tempo per la presentazione. L'architettura dell'attacco, la logica a batch adattivi, il filtro rispetto al caso, la fusione in comitati e il protocollo di valutazione sono stati progettati autonomamente.
