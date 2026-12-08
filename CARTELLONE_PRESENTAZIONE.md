# Contenuti per il Cartellone di Presentazione (Poster)

Questo file organizza i testi, i numeri chiave, gli schemi e i punti di riflessione pronti per essere impaginati in un **cartellone / poster di presentazione** (o slide di supporto per l'esame orale).

---

## INTESTAZIONE DEL CARTELLONE

- **Titolo principale**: **LADRO DI MODELLI: Simulazione di un Attacco di Model Extraction**
- **Sottotitolo**: *Come clonare il comportamento di un'intelligenza artificiale clinica interrogandola solo come una scatola nera*
- **Parole chiave**: Sicurezza AI · Machine Learning · Black-Box Attack · Programmazione a Oggetti (Python)

---

## RIQUADRO 1 — Il Problema e lo Scenario Biomedico

- **Cos'è il Model Extraction?**
  Un attacco informatico in cui un soggetto esterno riesce a costruire una **copia funzionante (Clone)** di un algoritmo di Machine Learning proprietario (**Vittima**) senza rubarne né il codice sorgente, né i pesi matematici, né il dataset privato, ma semplicemente facendogli domande e studiando le risposte.
- **Lo Scenario Simulato (Concorrenza Sleale Biotech)**:
  - Una startup medica offre un servizio diagnostico che predice il rischio di **insufficienza cardiaca (*Heart Failure*)** da **12 parametri clinici** (esami del sangue, età, frazione di eiezione, pressione, fumo, diabete...), rispondendo solo **`0` (Basso Rischio)** o **`1` (Alto Rischio)**.
  - Il dataset reale (*Heart Failure Clinical Records*, 299 pazienti) e le medie cliniche dei pazienti sono **chiusi e inaccessibili** dentro la Vittima.

---

## RIQUADRO 2 — Architettura Black-Box (Vittima vs. Ladro)

| Componente | La Vittima (`vittima.py`) | Il Ladro (`ladro.py`, `sondaggio.py`, `cloni.py`) |
| :--- | :--- | :--- |
| **Cosa possiede** | Dataset reale (299 pazienti), medie segrete, validatore fisiologico | Nessun dato medico iniziale; vede solo i 12 nomi dei campi |
| **Algoritmo ML** | **SVM (`SVC` con kernel curvo RBF)** + `StandardScaler` interno | **Comitati di Reti Neurali (`MLPClassifier`)** + `StandardScaler` |
| **Cosa espone** | Solo `.predici(dizionario_paziente) -> 0 / 1` | Interroga `.predici()` con pazienti sintetici generati ad hoc |
| **Gestione buchi** | Riempie i dati mancanti con le **vere medie segrete** del dataset | Riempie i dati mancanti con il **centro del range scoperto** |

> **Frase chiave per il poster**: *"La Vittima usa una SVM, il Clone usa Reti Neurali: architetture interne completamente diverse che arrivano a prendere le stesse decisioni."*

---

## RIQUADRO 3 — La Strategia Intelligente del Ladro (in 4 Mosse)

1. **Sondaggio Automatico dei Limiti (`Passo 0.1`)**
   Prima dell'attacco, il Ladro legge i campi pubblici e sonda i parametri nascosti dimezzando gli intervalli (*ricerca dicotomica* tramite gestione degli errori `try / except`) fino a scoprire i range accettati per tutti i 12 esami.
2. **Caccia ai Confini e Bilanciamento `0 / 1`**
   Campionando a caso escono quasi solo risposte `1` (`98.7%`). Il Ladro prende un paziente `0` e un paziente `1` già osservati, esplora attorno al loro **punto medio `(paz_0 + paz_1) / 2`** e usa il Clone per scegliere nuove domande sul confine e pareggiare le due classi.
3. **Filtro Anti-Illusione e Batch Adattivi (`50 → 100 → 200`)**
   Ogni clone viene testato su uno split `70/30`: se non batte la probabilità di indovinare a caso (classe maggioritaria) o risponde sempre uguale, viene **scartato**. Se l'apprendimento rallenta (`< +2%`), il batch raddoppia.
4. **Gara Continua e Controllo Versioni (stile Git)**
   A ogni sessione si sfidano su un batch fresco mai visto:
   - un **Consiglio/Comitato** di $\approx \sqrt{N}$ Reti Neurali addestrate su gruppi casuali di batch;
   - un **Modello Unico** addestrato su tutti i batch validi uniti;
   - il **Rollback** alla versione vincitrice precedente.

---

## RIQUADRO 4 — Risultati Sperimentali e Grafici da Esporre

### Numeri in evidenza (Big Numbers per il cartellone)
- **`93.3%` (`112 / 120`)**: Fedeltà raggiunta dal Clone vincitore (**`comitato_3gruppi`**, consiglio di 3 Reti Neurali) sul batch supplementare finale indipendente a 12 parametri.
- **`95.2%`**: Sovrapposizione della mappa decisionale 2D sui 2 esami del sangue principali (`serum_creatinine` e `creatinine_phosphokinase`).
- **`1.410` vs `1.413`**: Bilanciamento finale 50/50 ottenuto tra risposte `0` e `1` (partendo da `1` contro `74` nel primo batch casuale!).
- **`10 / 12`**: Batch promossi dal filtro di qualità su `2.823` interrogazioni complessive (~2 secondi di calcolo).

### I 2 Grafici da inserire nel cartellone (dalla cartella `output/`)
1. **`output/curva_fedelta.png`**
   - *Didascalia consigliata*: **"Andamento dell'attacco"**: durante le sessioni intermedie l'accuratezza oscilla attorno al `70–80%` perché i batch vengono generati deliberatamente *sulla linea di confine* (i casi più ambigui); sul test finale indipendente (pallino viola) la fedeltà globale sale al **`93.3%`**.
2. **`output/confronto_mappe_2d.png`**
   - *Didascalia consigliata*: **"Confronto dei confini decisionali 2D (Coppie 1-2, 1-3, 2-3)"**: quando vengono forniti insieme `serum_creatinine` e `creatinine_phosphokinase` (**Coppia 1-3**), il confine tratteggiato del Clone ricalca quello continuo della Vittima (**`95.2%`**). Quando invece `serum_creatinine` viene omesso (**Coppia 2-3**, **`50.7%`**), emerge l'effetto protettivo delle **medie segrete**: la Vittima usa la media reale dei pazienti sani (`1.39`), mentre il Clone usa la metà dell'intervallo clinico (`6.15`, zona ad alto rischio).

---

## RIQUADRO 5 — Oltre il Prototipo: Cosa Succede su Modelli Reali di Grandi Dimensioni?
*(Sezione di approfondimento critico per la presentazione orale e la conclusione del poster)*

Scalare un attacco di *Model Extraction* da un modello clinico a **12 parametri** a modelli industriali moderni (**migliaia o milioni di parametri**) introduce 4 grandi ostacoli:

1. **Maledizione della Dimensionalità (*Curse of Dimensionality*)**
   Lo spazio da esplorare cresce in modo esponenziale col numero di parametri: con decine o centinaia di variabili, sparare punti casuali o cercare coppie vicine sul confine richiede milioni di query invece di poche migliaia.
2. **Costo Computazionale delle "Gare" tra Modelli**
   Su 12 colonne addestrare un comitato di Reti Neurali e un Modello Unico a ogni sessione richiede pochi centesimi di secondo; su reti profonde o immagini/testi riaddestrare da zero più modelli a ogni turno diventerebbe proibitivo in termini di tempo e memoria (servirebbe aggiornamento incrementale dei pesi).
3. **Difese Lato Server e Rilevamento Anomalie**
   Un'API reale può difendersi limitando il numero di richieste per utente (*rate limiting*), addebitando un costo per query, oppure rilevando comportamenti sospetti (come le `316` richieste fuori scala del sondaggio limiti o raffica di pazienti sintetici tutti concentrati sul confine decisionale!).
4. **Informazione Povera delle Risposte Secche (`0` o `1`)**
   Quando la Vittima restituisce solo l'etichetta finale (`0` o `1`) anziché la percentuale di confidenza (es. `"rischio 78%"`), il Ladro è cieco rispetto alla pendenza interna del modello e deve spendere molte più interrogazioni per localizzare dove avviene il salto.
