# Riepilogo Completo del Progetto e delle Scelte Tecniche

Questo documento raccoglie in modo ordinato tutto il percorso di progettazione, il ragionamento dietro ogni scelta architetturale, i problemi tecnici affrontati e la struttura dettagliata di ciascun file del progetto **Ladro di Modelli** (*Model Extraction Attack*). È pensato come guida di riferimento per tutto il gruppo di lavoro.

---

## 1. Idea di Partenza e Scelta del Dominio

### L'obiettivo
Simulare un attacco di **furto funzionale di un modello di Machine Learning** (*Model Extraction*):
- Esiste un modello proprietario (**Vittima**) addestrato su dati privati.
- Un programma esterno (**Ladro**) non può leggere né il dataset originale né i parametri/pesi interni della Vittima: può solo inviarle domande e osservare le risposte (`0` oppure `1`), usandole per addestrare un proprio **Clone**.

### Perché lo scenario Biotech (*Heart Failure Clinical Records*)
Per collegare il tema informatico della sicurezza AI a un contesto scientifico e biomedicale concreto, è stato scelto il dataset clinico reale **Heart Failure Clinical Records** (UCI Repository, 299 pazienti):
- **12 parametri di input**, divisi in:
  - **7 parametri numerici continui**: `age`, `creatinine_phosphokinase` (CPK), `ejection_fraction`, `platelets`, `serum_creatinine`, `serum_sodium`, `time`;
  - **5 parametri binari (`0` = No, `1` = Sì)**: `anaemia`, `diabetes`, `high_blood_pressure`, `sex`, `smoking`.
- **1 uscita binaria (`DEATH_EVENT`)**: `0` (basso rischio / sopravvivenza) oppure `1` (alto rischio / evento critico).
- **Storia applicativa**: una startup medica espone via web il proprio algoritmo diagnostico proprietario; un concorrente interroga ripetutamente il servizio con pazienti sintetici per clonarne il comportamento senza possedere cartelle cliniche reali.

---

## 2. Ragionamento Progettuale e Motivazione delle Scelte

### 2.1 Costruzione della Vittima: incapsulamento e classi annidate
- **Algoritmo interno**: è stata scelta una **Support Vector Machine (`SVC` con kernel RBF)**, adatta a dataset di piccole dimensioni (299 esempi) e capace di creare confini decisionali non lineari.
- **Classi annidate invece di ereditarietà**: inizialmente si era valutato se legare `Vittima` e `ModelloSegreto` tramite ereditarietà, ma dal punto di vista logico `Vittima` *non è un tipo di* `ModelloSegreto`: `Vittima` è lo "sportello pubblico" che *contiene e usa* al suo interno `ModelloSegreto`. Per questo `ModelloSegreto` è stata annidata dentro `Vittima` e salvata nell'attributo privato `self.__modello_segreto` (con doppio trattino basso `__` per attivare l'incapsulamento di Python).
- **Input tramite dizionario e medie segrete**:
  - Un modello SVM addestrato su 12 colonne richiede matematicamente sempre 12 numeri. Tuttavia, in un caso clinico reale chi interroga il servizio potrebbe conoscere solo alcuni esami del paziente.
  - Si è quindi scelto di passare a `.predici(dati_paziente)` un **dizionario** `{nome_parametro: valore}` (molto leggibile per l'utente umano). Quando mancano alcune chiavi, `ModelloSegreto` le riempie automaticamente con le **medie calcolate sul dataset originale**, mantenute anch'esse **segrete** (`self.__medie`) per evitare fughe di informazioni statistiche sui pazienti reali.
- **Validatore di tipi e range clinici**: un software medico ben progettato rifiuta input assurdi (es. età negative o valori `2` su campi binari `0/1`). `ModelloSegreto` include quindi un controllore interno (`__controlla_valore`) che lancia `TypeError` o `ValueError` fuori dai limiti fisiologici.

### 2.2 Il blocco delle scale numeriche e lo `StandardScaler`
Durante il primo test sulla Vittima è emerso un problema bloccante: la SVM rispondeva `0` su tutti i 299 pazienti (`0` risposte `1` in tutto il dataset).
- **Causa**: i 12 parametri hanno ordini di grandezza incompatibili (`platelets` arriva a `900.000`, mentre `serum_creatinine` vale `~1.4` e `smoking` vale `0` o `1`). Nel calcolo delle distanze interne, le piastrine schiacciavano completamente gli altri 11 parametri.
- **Soluzione *(introdotta su suggerimento AI)***: inserimento di uno `StandardScaler` interno sia in `ModelloSegreto` sia in `CloneSingolo`. All'esterno i dizionari restano in unità mediche reali, ma internamente i 12 valori vengono riscalati attorno a zero con peso equilibrato.

### 2.3 Come ragiona il Ladro: sondaggio, confini e Rete Neurale universale
1. **Scoperta dei limiti (Passo `0.1`)**: il Ladro legge prima eventuali informazioni pubbliche del modulo (`INFO_PUBBLICHE`, come i campi Sì/No e l'età) senza consumare query; per gli esami clinici i cui limiti sono nascosti, invia valori di prova intercettando gli errori con `try / except` e dimezza gli intervalli (ricerca dicotomica) fino a ricostruire `[min, max]` di tutti e 12 i parametri.
2. **Ricerca semplice dei confini `0 ↔ 1` (punto medio tra classi opposte)**: poiché `vittima.predici()` restituisce solo `0` oppure `1` (uno scalino secco e non una probabilità continua), per esplorare il confine in modo semplice ed efficace il Ladro pesca a caso un paziente che ha dato `0` e uno che ha dato `1`, calcola il loro punto medio `(paziente_0 + paziente_1) / 2` con una variazione casuale del `5%–15%`, e fa scegliere al Clone congelato i candidati più vicini al bordo (`probabilità ≈ 0.5`).
3. **Scelta del modello Clone (`MLPClassifier` – Rete Neurale)**: il Ladro non deve dare per scontato che la Vittima sia una SVM. Una piccola Rete Neurale (*Multi-Layer Perceptron* a due strati nascosti `24 → 12`) funge da approssimatore generico capace di adattarsi a qualunque tipo di classificatore nascosto nella Vittima.

### 2.4 Batch da 50, filtro qualità contro il caso e gara tra Comitati
- **Perché batch da 50 e split 70/30**: con batch troppo piccoli (es. 20 esempi con split 80/20 = soli 4 esempi di test), gli unici punteggi matematicamente possibili erano `75%` (`3/4`) e `100%` (`4/4`), rendendo impossibile distinguere i modelli validi. Con **batch base da 50** e split **70% training / 30% test** (~15+ esempi di verifica) la misura di accuratezza ha una risoluzione fine, restando comunque velocissima (~2 secondi per l'intera simulazione). Se il punteggio migliora di meno del `2%` tra due sessioni, il batch **raddoppia automaticamente** (`50 → 100 → 200`).
- **Filtro di qualità**: un clone singolo viene promosso solo se:
  1. supera strettamente la **probabilità casuale della classe maggioritaria** nel suo batch (es. se un batch ha il `97%` di risposte `1`, fare `95%` viene bocciato!);
  2. **non risponde sempre con lo stesso numero** (evitando i falsi `100%` su dati tutti uguali).
- **Fusione tramite Gara ingegneristica e controllo versioni stile Git**: poiché in `scikit-learn` non si possono sommare direttamente le matrici dei pesi di due reti neurali diverse, a ogni sessione vengono costruiti e messi in gara su un **intero batch fresco mai visto in addestramento** tre sfidanti:
  1. **Comitato a gruppi casuali**: gli $N$ batch validi vengono divisi casualmente in $\approx \sqrt{N}$ gruppi; su ciascun gruppo si addestra una Rete Neurale applicando un *secondo sfalcio* di qualità, e i membri promossi votano pesati per la loro accuratezza;
  2. **Modello Unico**: una singola Rete Neurale addestrata sull'unione di tutti gli $N$ batch validi;
  3. **Rollback Git**: il modello vincitore della sessione precedente, così se un nuovo addestramento peggiora le prestazioni non si perde la versione migliore.

---

## 3. Pipeline Completa di Funzionamento

```mermaid
flowchart TD
    A["Passo 0.1: Lettura INFO_PUBBLICHE + Sondaggio limiti con try/except"] --> B["Passo 1.1: Raccolta casuale tabella v0"]
    B --> C["Passo 2.1: Addestramento c0 su v0 (70/30) + Filtro qualita"]
    B --> D["Passo 2.2: Raccolta casuale tabella fresca v1"]
    C --> E["Verifica di c0 su v1 intera (controllo stop > 95%)"]
    D --> E
    E --> F["Sessioni 2..12 - Passo k.1: Uso Clone congelato + memoria confini per generare v_nuova (bilanciando 0 e 1)"]
    E --> G["Sessioni 2..12 - Passo k.2: Valutazione batch precedente + Costruzione Comitato sqrt(N) e Modello Unico"]
    F --> H["Gara su v_nuova intera: Comitato vs Modello Unico vs Rollback Git"]
    G --> H
    H --> I{"Superata soglia 95% (battendo il caso) o fine sessioni?"}
    I -- "No (raddoppia batch se miglioramento < 2%)" --> F
    I -- "Si / Fine sessioni" --> J["Fase Finale: Batch supplementare indipendente (120 pazienti) + Mappe 2D e Curva Fedelta"]
```

---

## 4. Descrizione File per File

### `main.py` — Il Coordinatore
- `stampa_tabella_sessioni()`: stampa la cronologia completa delle sessioni e la radiografia dei membri del Modello Vincitore e dell'ultimo Consiglio/Comitato (numero dati, split train/test, accuratezza interna, peso di voto e batch assegnati).
- `avvia_progetto()`: esegue in ordine inizializzazione della Vittima sul dataset locale, attacco del Ladro, test supplementare finale e generazione dei grafici.

### `vittima.py` — La Scatola Nera Proprietaria
- Classe `Vittima`: espone `PARAMETRI`, `INFO_PUBBLICHE` e il solo metodo `.predici(dati_paziente)`.
- Classe annidata `ModelloSegreto`: carica il CSV, salva in attributi privati `__dataset`, `__medie`, `__scaler` e `__modello` (`SVC`), valida tipi e range con `__controlla_valore()` e restituisce `0` o `1`.

### `sondaggio.py` — Esplorazione dello Spazio e Scelta degli Input
- `scopri_limiti_parametri()`, `cerca_limiti_con_errori()` e `trova_bordo()`: implementano il Passo `0.1` combinando lettura dei metadati pubblici e una funzione unica di ricerca dicotomica verso il minimo (`verso = -1`) e verso il massimo (`verso = +1`).
- `genera_punto_casuale()` e `genera_punto_medio_confine()`: generano pazienti sintetici casuali oppure punti intermedi `(paziente_0 + paziente_1) / 2` con una variazione del `5%–15%` attorno al confine `0 ↔ 1`.
- `scegli_input_mirato()`: interroga il Clone congelato su 60 candidati per selezionare gli input della classe in minoranza più vicini alla frontiera decisionale (`probabilità ≈ 0.5`).

### `cloni.py` — Reti Neurali, Filtro Qualità e Comitati
- `CloneSingolo`: incapsula `StandardScaler` + `MLPClassifier(hidden_layer_sizes=(24, 12))`.
- `ModelloComitato`: gestisce la votazione ponderata tra uno o più `CloneSingolo` tramite `np.average`.
- `selezionatore()`: esegue lo split 70/30, salva in automatico `info_addestramento` e applica le regole di scarto contro il caso e contro i modelli a risposta costante.
- `preparatore_gara()` e `valuta_su_tabella_intera()`: costruiscono il Comitato a $\approx \sqrt{N}$ gruppi (con secondo sfalcio) e il Modello Unico, valutandoli sul batch fresco.

### `ladro.py` — Orchestratore dell'Attacco
- Classe `LadroDiModelli`: mantiene lo stato complessivo dell'attacco, raccoglie le tabelle `v0..v12` con `__raccogli_tabella()`, coordina `esegui_attacco()`, espone `.predici()` sul modello clonato attivo e genera il batch indipendente finale con `esegui_test_finale()`.

### `comparazione.py` — Analisi dei Parametri, Tabelle e Grafici
- `stima_classifica_parametri()`: misura quanto ciascuno dei 12 parametri fa cambiare risposta al modello, ordinandoli dal `1°` al `12°`.
- `stampa_tabelle_risultati()`: mostra a terminale la classifica dei parametri, i conteggi di accordo/errore sul test finale e un estratto delle interrogazioni.
- `mappe_2d()`: seleziona i 3 parametri continui più influenti, costruisce i 3 grafici sovrapposti sulle coppie `1-2`, `1-3`, `2-3` passando solo i 2 parametri sugli assi e salva `output/confronto_mappe_2d.png`.
- `disegna_curva_fedelta()`: traccia l'evoluzione della fedeltà rispetto al numero di query in `output/curva_fedelta.png`.

---

## 5. Interpretazione dei Risultati Sperimentali

1. **Dal campionamento cieco al bilanciamento `0 / 1`**:
   - Nel primo batch puramente casuale (`v0`), la Vittima risponde quasi sempre `1` (`1` zero contro `74` uni), perché estraendo numeri a caso su tutto il range fisiologico si cade spesso lontano dai valori tipici di un paziente sano.
   - Il filtro qualità impedisce di fermarsi sul falso `98.7%` iniziale, e il bilanciatore attivo basato sui punti medi `(paziente_0 + paziente_1) / 2` porta i dati raccolti a un equilibrio perfetto (`1.410` risposte `0` e `1.413` risposte `1` su `2.823` query).
2. **Perché durante le sessioni l'accuratezza è `~70–80%` e nel test finale sale al `93.3%`**:
   - Dalla Sessione 3 in poi, i batch `v_k` su cui si svolge la gara non sono punti generici, ma domande scelte **appositamente sul filo del confine `0 ↔ 1`** (i casi clinici più incerti in assoluto). All'ultima sessione vince il **`comitato_3gruppi`** (consiglio di 3 Reti Neurali).
   - Quando alla fine il Clone viene valutato sul **batch supplementare indipendente da 120 pazienti** distribuiti anche fuori dalla sola linea di confine, la fedeltà complessiva alla Vittima raggiunge il **`93.3%` (`112/120`, con errori perfettamente simmetrici: 4 falsi positivi e 4 falsi negativi)**.
3. **Cosa insegnano le 3 Mappe 2D (`60.4%`, `95.2%`, `50.7%`)**:
   - Nei grafici 2D vengono passati **solo i 2 parametri del grafico** (tra i 3 più influenti: `serum_creatinine`, `time`, `creatinine_phosphokinase`), lasciando che Vittima e Clone riempiano gli altri 10 con le rispettive medie interne.
   - Nella **Coppia 1-3** (`serum_creatinine` + `creatinine_phosphokinase`), i due esami ematici chiave sono forniti esplicitamente: i confini di Vittima e Clone quasi coincidono (**`95.2%`**).
   - Nella **Coppia 2-3** (`time` + `creatinine_phosphokinase`), invece, viene omesso proprio il parametro più importante (`serum_creatinine`): la Vittima inserisce la vera media segreta dei pazienti (`1.39` mg/dL, valore sano → ampia zona `0`), mentre il Clone — che non ha rubato le medie segrete del dataset — inserisce il punto centrale del range `[0.3, 12.0]`, cioè `6.15` mg/dL (valore critico → zona `0` ridotta a un solo angolo, **`50.7%`**). Questo dimostra visivamente come, per clonare anche il comportamento su dati incompleti, non basti rubare la frontiera decisionale ma servirebbe stimare anche le medie interne della Vittima.
