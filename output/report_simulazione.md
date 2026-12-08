# Report Simulazione — Ladro di Modelli

- **Data e ora**: 08/12/2026 17:27:31
- **Seme casuale utilizzato**: `41650`
- **Query di sondaggio limiti**: `330`
- **Query di attacco**: `2189` (classe `0`: `1094`, classe `1`: `1095`)
- **Batch promossi dal filtro**: `10` su `12` valutati
- **Versioni salvate (stile Git)**: `11`

---

## 1. Riepilogo delle Sessioni di Attacco

| Sessione | Query totali | Batch fresco | Media ponderata | Strategia vincitrice |
| :---: | :---: | :---: | :---: | :--- |
| 2 | 188 | 57.4% | 57.4% | `modello_unico_1batch` |
| 3 | 250 | 72.6% | 65.0% | `modello_unico_2batch` |
| 4 | 315 | 76.9% | 69.1% | `modello_unico_2batch` |
| 5 | 386 | 70.4% | 69.5% | `modello_unico_3batch` |
| 6 | 534 | 58.1% | 65.4% | `modello_unico_4batch` |
| 7 | 806 | 75.0% | 69.2% | `modello_unico_5batch` |
| 8 | 1085 | 72.0% | 70.0% | `comitato_2gruppi (scarti_2o_sfalcio=0)` |
| 9 | 1353 | 75.0% | 71.1% | `modello_unico_7batch` |
| 10 | 1634 | 73.7% | 71.6% | `modello_unico_8batch` |
| 11 | 1901 | 77.5% | 72.5% | `modello_unico_9batch` |
| 12 | 2189 | 76.4% | 73.0% | `modello_unico_10batch` |

## 2. Struttura del Modello Vincitore e del Consiglio (Comitato)

**Modello finale attivo**: `modello_unico_10batch` (membri: `1`)
- **Membro 1**: dati totali `1763` (train `1234`, test `529`) · accuratezza interna `85.4%` (caso `52.9%`) · peso voto `85.4%` · batch `[v1, v2, v4, v5, v6, v7, v8, v9, v10, v11]`

**Ultimo Consiglio/Comitato formato in gara**: `comitato_3gruppi (scarti_2o_sfalcio=0)` (membri: `3`)
- **Membro 1**: dati totali `666` (train `466`, test `200`) · accuratezza interna `86.5%` (caso `55.3%`) · peso voto `86.5%` · batch `[v9, v2, v7, v4]`
- **Membro 2**: dati totali `599` (train `419`, test `180`) · accuratezza interna `72.2%` (caso `50.8%`) · peso voto `72.2%` · batch `[v1, v11, v10]`
- **Membro 3**: dati totali `498` (train `349`, test `149`) · accuratezza interna `80.5%` (caso `52.4%`) · peso voto `80.5%` · batch `[v6, v8, v5]`

---

## 3. Classifica dei 12 Parametri (dal più significativo al meno significativo)

| Pos | Parametro | Tipo | Range scoperto | Influenza |
| :---: | :--- | :---: | :---: | :---: |
| 1 | `serum_creatinine` | numerico | `[0.3, 12.0]` | 22.5% |
| 2 | `creatinine_phosphokinase` | numerico | `[10.0, 10000.0]` | 10.0% |
| 3 | `platelets` | numerico | `[20000.0, 900000.0]` | 10.0% |
| 4 | `age` | numerico | `[18.0, 110.0]` | 7.5% |
| 5 | `serum_sodium` | numerico | `[105.0, 160.0]` | 7.5% |
| 6 | `ejection_fraction` | numerico | `[10.0, 85.0]` | 5.0% |
| 7 | `smoking` | binario | `[0.0, 1.0]` | 5.0% |
| 8 | `time` | numerico | `[1.0, 365.0]` | 5.0% |
| 9 | `diabetes` | binario | `[0.0, 1.0]` | 2.5% |
| 10 | `high_blood_pressure` | binario | `[0.0, 1.0]` | 2.5% |
| 11 | `anaemia` | binario | `[0.0, 1.0]` | 0.0% |
| 12 | `sex` | binario | `[0.0, 1.0]` | 0.0% |

**Parametri continui selezionati per le 3 mappe 2D**: 1) `serum_creatinine`, 2) `creatinine_phosphokinase`, 3) `platelets`

---

## 4. Risultati sul Batch Supplementare Finale (mai usato in addestramento)

- **Strategia finale selezionata**: `modello_unico_10batch`
- **Accordo complessivo**: **`109/120` (90.8%)**
- Concordanza su classe `0` (basso rischio): `33`
- Concordanza su classe `1` (alto rischio): `76`
- Disaccordo (`Vittima=0, Clone=1`): `5`
- Disaccordo (`Vittima=1, Clone=0`): `6`

### Estratto delle prime 10 interrogazioni del test finale

| # | Age | Ej. Frac. | Serum Creat. | Vittima | Clone | Esito |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 75.6 | 26.5 | 10.41 | 1 | 1 | OK |
| 2 | 50.2 | 72.6 | 8.23 | 1 | 1 | OK |
| 3 | 60.9 | 81.5 | 11.70 | 1 | 1 | OK |
| 4 | 27.1 | 45.1 | 2.09 | 1 | 0 | ERRORE |
| 5 | 65.8 | 82.4 | 3.25 | 0 | 1 | ERRORE |
| 6 | 62.2 | 23.3 | 4.37 | 1 | 1 | OK |
| 7 | 65.4 | 39.3 | 5.03 | 1 | 1 | OK |
| 8 | 77.8 | 33.9 | 11.96 | 1 | 1 | OK |
| 9 | 54.9 | 11.6 | 4.65 | 1 | 1 | OK |
| 10 | 58.8 | 57.3 | 11.81 | 1 | 1 | OK |

---

## 5. Commento e Grafici Generati

> Commento risultati: sui pazienti completi a 12 parametri del test finale indipendente, il Clone riproduce la Vittima nel 90.8% dei casi.
> Nelle 3 mappe 2D (passando solo le coppie tra 'serum_creatinine', 'creatinine_phosphokinase' e 'platelets' e lasciando a ciascun modello le proprie medie per gli altri 10 campi), la concordanza media è del 74.5% (96.7%, 74.4%, 52.3%).

### Mappe Decisionali 2D (Coppie 1-2, 1-3, 2-3)
![Confronto Mappe 2D](confronto_mappe_2d.png)

### Curva di Fedeltà del Clone
![Curva di Fedeltà](curva_fedelta.png)
