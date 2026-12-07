"""
================================================================================
FILE: cloni.py
RUOLO NEL PROGETTO:
    Contiene i modelli di Machine Learning usati dal Ladro per imitare la Vittima
    e tutte le regole di controllo qualita e fusione dei modelli:

    1. `CloneSingolo`: una Rete Neurale (`MLPClassifier`, scelta come modello
       universale capace di imitare qualunque algoritmo) abbinata al proprio
       `StandardScaler` interno.
    2. `ModelloComitato`: un "consiglio" di uno o piu `CloneSingolo` che votano
       insieme pesando ogni voto in base all'accuratezza del singolo membro.
    3. Filtro di qualita (split 70/30): scarta i modelli che non battono la
       probabilita casuale della classe maggioritaria o che rispondono sempre
       con lo stesso valore (evitando falsi 100% su batch sbilanciati).
    4. Preparazione della Gara: costruisce a ogni sessione sia il Comitato a
       gruppi casuali (~radice quadrata di N, con secondo sfalcio) sia il
       Modello Unico addestrato su tutti i batch validi.
================================================================================
"""

import math
import random
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


class CloneSingolo:
    """
    Rappresenta un singolo clone basato su Rete Neurale (Multi-Layer Perceptron)
    con due strati nascosti da 24 e 12 neuroni.
    """

    def __init__(self, seme=42):
        # NOTA DI TRASPARENZA (supporto AI): StandardScaler introdotto per portare
        # tutti i 12 parametri sulla stessa scala prima di addestrare la Rete Neurale.
        self.scaler = StandardScaler()
        self.rete = MLPClassifier(
            hidden_layer_sizes=(24, 12),
            solver="lbfgs",
            max_iter=1000,
            random_state=seme,
        )
        # Dizionario descrittivo popolato dopo l'addestramento per ispezionare il consiglio
        self.info_addestramento = {}

    def addestra(self, X, y):
        """Normalizza i dati di training e addestra i pesi della Rete Neurale."""
        X_norm = self.scaler.fit_transform(X)
        self.rete.fit(X_norm, y)

    def predici_array(self, X):
        """Restituisce un array di predizioni (0 o 1) per una tabella X di pazienti."""
        X_norm = self.scaler.transform(X)
        return self.rete.predict(X_norm)

    def probabilita_uno(self, X):
        """
        Restituisce per ogni riga di X la probabilita stimata (0.0 -> 1.0)
        che la risposta sia 1.
        """
        X_norm = self.scaler.transform(X)
        tabella_prob = self.rete.predict_proba(X_norm)
        classi = list(self.rete.classes_)

        if 1 in classi:
            colonna_1 = classi.index(1)
            return tabella_prob[:, colonna_1]
        return np.zeros(len(X))


class ModelloComitato:
    """
    Rappresenta un modello fuso: puo contenere piu cloni che votano in consiglio
    (Comitato a gruppi) oppure 1 solo clone (Modello Unico), esponendo sempre
    gli stessi metodi `.predici()` e `.predici_array()`.
    """

    def __init__(self, lista_cloni, lista_pesi, parametri, nome_strategia):
        self.cloni = lista_cloni
        self.pesi = lista_pesi
        self.parametri = parametri
        self.strategia = nome_strategia

    def probabilita_uno(self, X):
        """Media ponderata delle probabilita espresse da ciascun membro del consiglio."""
        somma_voti = np.zeros(len(X))
        somma_pesi = 0.0

        for i in range(len(self.cloni)):
            clone = self.cloni[i]
            peso = self.pesi[i]
            somma_voti = somma_voti + clone.probabilita_uno(X) * peso
            somma_pesi = somma_pesi + peso

        if somma_pesi == 0.0:
            return somma_voti
        return somma_voti / somma_pesi

    def predici_array(self, X):
        """Converte la probabilita media del comitato in decisione secca 0 o 1 (soglia 0.5)."""
        prob = self.probabilita_uno(X)
        risultati = []
        for valore in prob:
            if valore >= 0.5:
                risultati.append(1)
            else:
                risultati.append(0)
        return np.array(risultati, dtype=int)

    def predici(self, dati_paziente, limiti_parametri):
        """
        Predice 0 o 1 per un dizionario paziente (anche parziale).
        Eventuali chiavi mancanti vengono riempite con il centro del range scoperto dal Ladro.
        """
        riga = []
        for nome in self.parametri:
            if nome in dati_paziente and dati_paziente[nome] is not None:
                riga.append(float(dati_paziente[nome]))
            else:
                riga.append(float(limiti_parametri[nome]["medio"]))

        matrice = np.array([riga], dtype=float)
        return int(self.predici_array(matrice)[0])


# ==============================================================================
# FUNZIONI DI ADDESTRAMENTO, FILTRO QUALITA E COSTRUZIONE SFIDANTI IN GARA
# ==============================================================================

def addestra_e_controlla_qualita(X, y, quota_test, seme_modello):
    """
    Divide la tabella (X, y) in addestramento (70%) e verifica interna (30%),
    addestra un `CloneSingolo` e applica il filtro di qualita progettato:
    - Scarta il modello se emette sempre la stessa risposta su tutti i dati;
    - Scarta il modello se la sua accuratezza sul 30% di test non supera la
      probabilita di indovinare buttando sempre la classe piu frequente (`prob_caso`).
    """
    n = len(y)
    indici = list(range(n))
    rng_locale = random.Random(seme_modello)
    rng_locale.shuffle(indici)

    n_test = max(4, int(round(n * quota_test)))
    n_train = n - n_test
    indici_train = indici[:n_train]
    indici_test = indici[n_train:]

    # Se nella tabella esistono sia 0 che 1, garantiamo che il training ne veda almeno uno per tipo
    classi_tabella = set(y.tolist())
    classi_train = set(y[indici_train].tolist())
    if len(classi_tabella) > 1 and len(classi_train) < 2:
        for pos in range(len(indici_test)):
            if y[indici_test[pos]] not in classi_train:
                scambio = indici_train[0]
                indici_train[0] = indici_test[pos]
                indici_test[pos] = scambio
                break

    clone = CloneSingolo(seme=seme_modello)
    clone.addestra(X[indici_train], y[indici_train])

    # Calcolo accuratezza sul 30% di test interno
    pred_test = clone.predici_array(X[indici_test])
    corretti = int(np.sum(pred_test == y[indici_test]))
    acc_test = corretti / len(indici_test)

    # Calcolo della soglia casuale (percentuale della classe maggioritaria nel batch)
    quota_0 = float(np.mean(y == 0))
    quota_1 = 1.0 - quota_0
    prob_caso = max(quota_0, quota_1)

    # Verifica che il clone non sia "pigro" (tutte risposte uguali, inclusi i falsi 100%)
    pred_tutte = clone.predici_array(X)
    tutte_uguali = len(set(pred_tutte.tolist())) <= 1

    valido = True
    motivo = "valido"
    if tutte_uguali:
        valido = False
        motivo = "scartato (risposte tutte uguali)"
    elif acc_test <= prob_caso:
        valido = False
        motivo = f"scartato (acc {acc_test:.1%} <= caso {prob_caso:.1%})"

    return {
        "valido": valido,
        "clone": clone,
        "acc_test": acc_test,
        "prob_caso": prob_caso,
        "n_totale": n,
        "n_train": len(indici_train),
        "n_test": len(indici_test),
        "motivo": motivo,
    }


def unisci_tabelle(lista_tabelle):
    """Unisce le righe X e le risposte y di piu batch in un'unica tabella."""
    tutte_X = []
    tutte_y = []
    for elemento in lista_tabelle:
        for riga in elemento["X"]:
            tutte_X.append(riga)
        for etichetta in elemento["y"]:
            tutte_y.append(int(etichetta))
    return np.array(tutte_X, dtype=float), np.array(tutte_y, dtype=int)


def prepara_modelli_in_gara(batch_validi, parametri, quota_test, seme_round):
    """
    A partire dai batch validi accumulati finora, costruisce i due sfidanti:
    1. Comitato a gruppi casuali: divide gli N batch validi in ~sqrt(N) gruppi,
       addestra una Rete Neurale su ciascun gruppo, scarta i gruppi bocciati al
       controllo qualita ("secondo sfalcio") e unisce i promossi in votazione pesata.
    2. Modello Unico: addestra una singola Rete Neurale sull'unione di tutti i batch validi.

    Restituisce `(lista_candidati, ultimo_comitato_creato)`.
    """
    candidati = []
    ultimo_comitato = None
    n_validi = len(batch_validi)

    if n_validi == 0:
        return candidati, ultimo_comitato

    # --- SFIDANTE 1: Comitato a gruppi casuali (~radice quadrata di N) ---
    if n_validi >= 2:
        indici = list(range(n_validi))
        rng_gruppi = random.Random(seme_round)
        rng_gruppi.shuffle(indici)

        numero_gruppi = max(2, int(round(math.sqrt(n_validi))))
        gruppi = []
        for _ in range(numero_gruppi):
            gruppi.append([])
        for pos in range(len(indici)):
            gruppi[pos % numero_gruppi].append(batch_validi[indici[pos]])

        cloni_promossi = []
        pesi_promossi = []
        scarti_secondo_sfalcio = 0

        for g in range(len(gruppi)):
            nomi_batch_g = [elem["nome"] for elem in gruppi[g]]
            X_gruppo, y_gruppo = unisci_tabelle(gruppi[g])
            esito_g = addestra_e_controlla_qualita(
                X_gruppo, y_gruppo, quota_test, seme_round + 100 + g
            )
            if esito_g["valido"]:
                esito_g["clone"].info_addestramento = {
                    "batch": nomi_batch_g,
                    "n_totale": esito_g["n_totale"],
                    "n_train": esito_g["n_train"],
                    "n_test": esito_g["n_test"],
                    "acc_test": esito_g["acc_test"],
                    "prob_caso": esito_g["prob_caso"],
                }
                cloni_promossi.append(esito_g["clone"])
                pesi_promossi.append(esito_g["acc_test"])
            else:
                scarti_secondo_sfalcio += 1

        if len(cloni_promossi) > 0:
            nome = (
                f"comitato_{len(cloni_promossi)}gruppi"
                f" (scarti_2o_sfalcio={scarti_secondo_sfalcio})"
            )
            ultimo_comitato = ModelloComitato(
                cloni_promossi, pesi_promossi, parametri, nome
            )
            candidati.append(ultimo_comitato)

    # --- SFIDANTE 2: Modello Unico su tutti i batch validi ---
    nomi_tutti = [elem["nome"] for elem in batch_validi]
    X_unito, y_unito = unisci_tabelle(batch_validi)
    esito_unico = addestra_e_controlla_qualita(
        X_unito, y_unito, quota_test, seme_round + 500
    )

    if esito_unico["valido"]:
        esito_unico["clone"].info_addestramento = {
            "batch": nomi_tutti,
            "n_totale": esito_unico["n_totale"],
            "n_train": esito_unico["n_train"],
            "n_test": esito_unico["n_test"],
            "acc_test": esito_unico["acc_test"],
            "prob_caso": esito_unico["prob_caso"],
        }
        candidati.append(
            ModelloComitato(
                [esito_unico["clone"]],
                [esito_unico["acc_test"]],
                parametri,
                f"modello_unico_{n_validi}batch",
            )
        )
    elif n_validi == 1:
        primo = batch_validi[0]
        candidati.append(
            ModelloComitato(
                [primo["clone"]],
                [primo["score"]],
                parametri,
                "clone_singolo_iniziale",
            )
        )

    return candidati, ultimo_comitato


def valuta_su_tabella_intera(modello, tabella):
    """
    Valuta un candidato su un intero batch fresco mai usato in addestramento.
    Restituisce `(accuratezza, risposte_tutte_uguali, batte_il_caso)`.
    """
    pred = modello.predici_array(tabella["X"])
    acc = float(np.mean(pred == tabella["y"]))
    quota_0 = float(np.mean(tabella["y"] == 0))
    prob_caso = max(quota_0, 1.0 - quota_0)
    tutte_uguali = len(set(pred.tolist())) <= 1
    batte_il_caso = acc > prob_caso
    return acc, tutte_uguali, batte_il_caso
