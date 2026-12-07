# Appunti di Sviluppo: Criticità, Miglioramenti Futuri e Approfondimenti

Questo documento raccoglie tutti gli **appunti presi durante la progettazione**, l'**analisi critica finale** (errori sottili, inefficienze e limiti attuali), i **possibili upgrade futuri**, le **complicazioni su modelli di grandi dimensioni** (utili per l'orale) e la **spiegazione dei costrutti Python avanzati** accantonati per mantenere il codice semplice e fedele al programma del corso.

---

## 1. Analisi Critica dell'Implementazione Attuale (Errori Sottili e Inefficienze)

### 1.1 Lato Vittima (`vittima.py`)
1. **Addestramento sull'intero dataset senza split iniziale**:
   - `ModelloSegreto` addestra la `SVC()` su tutti i 299 pazienti del CSV, senza tenere da parte un 20% di pazienti reali per misurare quanto la Vittima stessa sia precisa in medicina. Ai fini del *Model Extraction* non è un blocco (perché l'obiettivo del Ladro è copiare qualsiasi cosa faccia la Vittima, giusta o sbagliata che sia), ma in un vero prodotto clinico andrebbe verificato che la Vittima non stia facendo *overfitting* sui 299 casi.
2. **Imputazione con la media aritmetica sui 5 parametri binari (`0` / `1`)**:
   - Quando un dizionario omette un campo binario come `smoking` o `diabetes`, `ModelloSegreto` inserisce la media aritmetica della colonna (es. `0.32` o `0.41`), che non è né `0` né `1`. La SVM accetta senza problemi numeri decimali, ma dal punto di vista logico/clinico per i campi binari sarebbe più coerente inserire la **moda** (il valore più frequente, `0` oppure `1`) e per i continui molto asimmetrici (come `creatinine_phosphokinase`) la **mediana**.
3. **La colonna `time` nel dataset clinico**:
   - Nel dataset *Heart Failure*, `time` indica i giorni di osservazione del paziente. In uno scenario ospedaliero reale, alla prima visita questo valore non è noto in anticipo (usarlo come input predittivo in medicina è una forma di *data leakage* clinico, anche se qui il dataset viene usato solo come banco di prova numerico a 12 dimensioni).
4. **Isolamento della classe annidata in locale**:
   - L'istanza `self.__modello_segreto` è privata (`__`), quindi il Ladro non può leggerla. Tuttavia, poiché il codice gira tutto sulla stessa macchina e il file `.csv` è nella stessa cartella, in una simulazione reale di sicurezza la Vittima dovrebbe risiedere su un **server remoto** (interrogabile solo via rete/API HTTP) così che file `.csv` e codice sorgente siano fisicamente inaccessibili.

### 1.2 Lato Ladro e Valutazione (`ladro.py`, `sondaggio.py`, `cloni.py`, `comparazione.py`)
1. **Soglia di stop al `95%` valutata sui batch "di confine"**:
   - Dalla Sessione 3 in poi, i nuovi batch `v_k` vengono generati **appositamente sul confine `0 ↔ 1`** (dove la probabilità stimata è `≈ 0.5`, cioè i punti più ambigui e difficili dell'intero spazio).
   - Usare proprio quel batch "estremo" anche per verificare se abbiamo superato il `95%` rende quasi impossibile lo stop anticipato: sui punti di confine il Clone segna `~72%–82%` anche quando sull'intero spazio dei pazienti è già arrivato al **`95.0%`** (come dimostrato dal test supplementare finale!).
2. **Mancata stima delle medie segrete della Vittima**:
   - Quando riceve un dizionario incompleto (come nelle 3 mappe 2D), il Clone riempie i parametri mancanti con la **metà del range scoperto** `(min + max) / 2` anziché con una stima della media reale.
   - Per `serum_creatinine` (range `[0.3, 12.0]`), la metà range vale **`6.15`** (valore patologico grave, zona `1`), mentre la media segreta reale della Vittima vale **`1.39`** (valore sano, zona `0`). È esattamente questo scarto a far scendere la **Coppia 2-3** al `52.3%` mentre la **Coppia 1-2** tocca il `96.8%`!
3. **Conversione continua `lista -> dizionario -> array NumPy`**:
   - Interagire con `.predici(dizionario)` un paziente alla volta è chiarissimo da leggere per un umano, ma obbliga Python a creare migliaia di dizionari e array `1 × 12`. Su 2.700 query impiega ~2 secondi; se le query fossero 500.000 diventerebbe un collo di bottiglia e converrebbe passare matrici NumPy a blocchi (*batch*).
4. **Visibilità del sondaggio tramite errori (`316` query fuori scala)**:
   - Al Passo `0.1` il Ladro provoca deliberatamente decine di `ValueError` per trovare `[min, max]`. Un sistema reale dotato di monitoraggio di sicurezza bloccherebbe subito un utente che invia centinaia di valori illegali consecutivi.

---

## 2. Upgrade e Miglioramenti Futuri Appuntati in Chat

### Upgrade 1 — Sondaggio dei parametri *senza* errori di validazione
Se la Vittima non avesse un validatore e accettasse qualsiasi numero (anche `-1000` o `99999999`) senza lanciare errori:
- Il Ladro può partire da valori piccoli (`0`, `1`, `10`, `100`, `1000`...) variando un parametro alla volta e cercando **l'intervallo attivo** in cui la risposta della Vittima effettivamente cambia tra `0` e `1`.
- Oltre una certa soglia (es. creatinina sopra `15` o sotto `0`), l'uscita smette completamente di cambiare (*saturazione*): in questo modo il Ladro circoscrive la "zona viva" del modello senza bisogno di alcun messaggio di errore.

### Upgrade 2 — Scelta dinamica fin dall'inizio della dimensione del batch
Al momento il batch parte fisso da `50` e raddoppia (`100 → 200`) quando il miglioramento scende sotto il `+2%`. Per renderlo dinamico già al Passo `1.1` in funzione del modello da attaccare:
- Si può legare la dimensione iniziale sia al **numero di parametri $d$** letti da `Vittima.PARAMETRI` (es. una regola empirica $N_0 = \max(40,\; 5 \cdot d)$), sia alla **precisione minima desiderata sul test interno**: se vogliamo che ogni singolo errore sul 30% di verifica pesi al massimo il `2.5%` (per non avere scalini grossolani vicino alla soglia del `95%`), servono almeno $1 / 0.025 = 40$ esempi di test, cioè un batch di circa $40 / 0.30 \approx 130$ esempi.

### Upgrade 3 — Rubare anche le "Medie Segrete" della Vittima
Il Ladro può stimare i valori medi nascosti dentro `ModelloSegreto` senza mai leggerli:
1. Prima interroga la Vittima omettendo un parametro importante (es. passa solo `{"creatinine_phosphokinase": x}`) e osserva dove cade la risposta;
2. Poi ripete le stesse query passando esplicitamente anche `serum_creatinine` a vari livelli (`1.0`, `1.5`, `2.0`, `3.0`...) finché trova il valore che riproduce **esattamente** lo stesso comportamento della richiesta incompleta! Quel valore è un'ottima approssimazione della media segreta usata dalla Vittima.

### Upgrade 4 — Doppio banco di prova: "Batch di Confine" vs. " Termometro Globale"
Per far funzionare lo stop automatico al `95%` risparmiando query:
- Usare i punti generati sul confine `0 ↔ 1` per **addestrare** i cloni (dove insegnano di più);
- Tenere da parte un piccolo **set fisso di 100 punti casuali globali** come "termometro imparziale" a fine di ogni sessione per decidere quando la fedeltà generale ha davvero superato il `95%`.

---

## 3. Complicazioni su Modelli Reali a Molti Parametri (Appunti per l'Orale)

Cosa succederebbe se la Vittima non avesse 12 parametri, ma **1.000 o 1.000.000 di parametri** (es. modelli per immagini ad alta risoluzione, audio o linguaggio)?

1. **Maledizione della Dimensionalità (*Curse of Dimensionality*)**:
   - Per coprire ogni asse anche solo con 2 punti (basso/alto), in 2D servono $2^2 = 4$ query, in 12D servono $2^{12} = 4.096$ query, ma già con 100 parametri servirebbero $2^{100} \approx 10^{30}$ query! Cercare la coppia opposta più vicina nello spazio diventa inefficace perché in alta dimensione tutti i punti risultano lontanissimi tra loro.
2. **Insostenibilità computazionale delle "Gare" con riaddestramento**:
   - Nel nostro prototipo, riaddestrare da zero a ogni sessione 3 Reti Neurali del Comitato + 1 Modello Unico richiede pochi millisecondi. Su dataset da milioni di esempi e reti grandi richiederebbe ore o giorni di GPU a ogni sessione: bisognerebbe passare all'aggiornamento incrementale di un singolo modello (*online learning* / `partial_fit`).
3. **Contromisure delle API reali**:
   - *Rate limiting* e costi per chiamata (fare milioni di query costerebbe migliaia di euro o porterebbe al ban dell'account);
   - *Rilevamento di attacchi (Extraction Detection)*: i server monitorano la distribuzione delle richieste; se notano migliaia di pazienti sintetici innaturali concentrati tutti attorno alla frontiera decisionale, bloccano l'attaccante.
4. **Etichette secche (`0/1`) contro probabilità continue**:
   - Su modelli grandi, ricevere solo `0` o `1` fornisce pochissima informazione per query (1 solo bit per domanda!). Nella realtà molti attacchi sfruttano API che restituiscono le probabilità complete (es. `0.83`), che permettono al clone di imparare con molte meno domande.

---

## 4. Curiosità Tecnica: i Costrutti Python Avanzati Rimossi nella Pulizia

Durante lo sviluppo iniziale erano comparsi 4 strumenti avanzati di Python/librerie, poi sostituiti con cicli `for`, liste e classi semplici per mantenere il codice 100% leggibile e coerente col corso. Ecco cosa sono e a cosa servono nella programmazione professionale:

### 4.1 `ThreadPoolExecutor` (`concurrent.futures`) — Vero parallelismo a thread
Permette di far eseguire a Python due funzioni **contemporaneamente** (es. mentre una funzione interroga la Vittima — magari aspettando la risposta via internet — un'altra funzione su un secondo thread addestra la Rete Neurale sul batch precedente):
```python
from concurrent.futures import ThreadPoolExecutor

with ThreadPoolExecutor(max_workers=2) as pool:
    lavoro_addestramento = pool.submit(addestra_clone, tabella_vecchia)
    lavoro_raccolta = pool.submit(raccogli_nuova_tabella, vittima)

    clone_pronto = lavoro_addestramento.result()
    tabella_nuova = lavoro_raccolta.result()
```
*(Nel nostro codice attuale otteniamo lo stesso isolamento logico salvando `clone_congelato = self.modello_attivo` prima di creare i nuovi modelli, eseguendo poi i due passi uno dopo l'altro).*

### 4.2 `Pipeline` (`sklearn.pipeline`) — Catena automatica Scaler + Modello
Invece di creare e chiamare separatamente `self.scaler` e `self.rete` (come facciamo ora nella nostra classe `CloneSingolo`), `scikit-learn` offre `Pipeline`, che incolla più passaggi in un oggetto unico così da non dimenticare mai di normalizzare i dati prima di `.predict()`:
```python
from sklearn.pipeline import Pipeline

catena = Pipeline([
    ("scaler", StandardScaler()),
    ("mlp", MLPClassifier(hidden_layer_sizes=(24, 12))),
])
catena.fit(X_train, y_train)   # normalizza X_train e addestra la rete in un colpo solo
pred = catena.predict(X_test)  # normalizza X_test con le stesse medie e predice
```

### 4.3 `copy.deepcopy` — Copia indipendente di oggetti complessi
In Python, scrivere `b = a` su una lista o su un oggetto **non crea una copia**, ma solo una seconda etichetta che punta allo stesso oggetto in memoria (se modifichi `b`, cambia anche `a`!). `copy.deepcopy(a)` duplica ricorsivamente l'intero oggetto e tutto ciò che contiene, creando un clone totalmente indipendente. *(Nel nostro codice finale non serve perché a ogni sessione creiamo oggetti `CloneSingolo` nuovi senza mai sovrascrivere quelli vecchi salvati nella cronologia Git).*

### 4.4 Vettorizzazione `NumPy` (`np.linalg.norm`, `np.argsort`, `np.vstack`)
In NumPy molte operazioni scritte con doppi cicli `for` in Python puro possono essere eseguite in blocco in linguaggio C (molto più veloce su milioni di righe):
- `np.linalg.norm(A - b, axis=1)`: calcola in una sola riga la distanza euclidea ($\sqrt{\sum \Delta x_i^2}$) tra un punto `b` e tutte le righe della matrice `A` contemporaneamente;
- `np.argsort(vettore)`: restituisce gli indici che ordinerebbero il vettore dal valore più piccolo al più grande;
- `np.vstack([X1, X2])`: impila verticalmente due matrici una sopra l'altra per unirne le righe.

---

## 5. Nota sulla Metodologia di Lavoro (Studente + Supporto AI)

Il progetto è stato sviluppato separando nettamente **progettazione logica** e **stesura sintattica**:
- **Ideazione e problem solving umano**: scelta dello scenario e della struttura annidata `Vittima`/`ModelloSegreto`, interfaccia a dizionario con imputazione delle medie segrete, sondaggio dei limiti, caccia ai punti/coppie/terzetti di confine `0 ↔ 1`, bilanciamento attivo delle classi, regola di filtro contro la probabilità del caso, architettura di gara tra Comitato a $\approx \sqrt{N}$ gruppi (con secondo sfalcio), Modello Unico e Rollback stile Git, raddoppio adattivo dei batch e schema di comparazione sulle 3 coppie dei parametri più significativi.
- **Contributo tecnico puntuale dell'AI**: traduzione in sintassi Python allineata al corso, segnalazione dell'impossibilità aritmetica di ottenere percentuali intermedie su test da 4 campioni (risolta dall'utente alzando il batch a 50 con split 70/30) e introduzione di `StandardScaler` per risolvere il collasso numerico causato dalla scala delle piastrine (`~300.000`) rispetto ai parametri binari (`0/1`).
