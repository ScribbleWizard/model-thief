"""
================================================================================
FILE: cloni.py
RUOLO NEL PROGETTO:
    Contiene i modelli di Machine Learning usati dal Ladro per imitare la Vittima
    e tutte le regole di controllo qualità e fusione dei modelli:

    1. `CloneSingolo`: una Rete Neurale (`MLPClassifier`, scelta come modello
       universale capace di imitare qualunque algoritmo) abbinata al proprio
       `StandardScaler` interno.
    2. `ModelloComitato`: un "consiglio" di uno o più `CloneSingolo` che votano
       insieme usando una media pesata (`np.average`) in base all'accuratezza
       di ciascun membro.
    3. `selezionatore`: divide i dati (70/30), addestra un `CloneSingolo`,
       salva in automatico `info_addestramento` e scarta i modelli che non
       battono il caso o rispondono sempre uguale.
    4. `preparatore_gara`: costruisce a ogni sessione sia il Comitato a gruppi
       casuali (~radice quadrata di N, con secondo sfalcio) sia il Modello Unico.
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
        # Dizionario descrittivo popolato dal selezionatore per ispezionare il consiglio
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
        Normalizza X con lo scaler del clone e restituisce la probabilità
        stimata (0.0 -> 1.0) che la risposta sia 1.
        """
        X_norm = self.scaler.transform(X)
        tabella_prob = self.rete.predict_proba(X_norm)
        classi = list(self.rete.classes_)

        if 1 in classi:
            return tabella_prob[:, classi.index(1)]
        return np.zeros(len(X))


class ModelloComitato:
    """
    Rappresenta un modello fuso: può contenere più cloni che votano in consiglio
    (Comitato a gruppi) oppure 1 solo clone (Modello Unico), esponendo sempre
    gli stessi metodi `.predici()` e `.predici_array()`.
    """

    def __init__(self, lista_cloni, lista_pesi, parametri, nome_strategia):
        self.cloni = lista_cloni
        self.pesi = lista_pesi
        self.parametri = parametri
        self.strategia = nome_strategia

    def probabilita_uno(self, X):
        """
        Calcola la media ponderata dei voti di tutti i membri del consiglio
        usando `np.average` (la normalizzazione avviene dentro ciascun membro).
        """
        if sum(self.pesi) == 0.0:
            return np.zeros(len(X))
        voti = [clone.probabilita_uno(X) for clone in self.cloni]
        return np.average(voti, axis=0, weights=self.pesi)

    def predici_array(self, X):
        """Converte la probabilità media del comitato in decisione secca 0 o 1 (soglia 0.5)."""
        return (self.probabilita_uno(X) >= 0.5).astype(int)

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
# FUNZIONI DI SELEZIONE, UNIONE TABELLE E PREPARAZIONE SFIDANTI IN GARA
# ==============================================================================

def selezionatore(X, y, quota_test, seme_modello, nomi_batch=None):
    """
    Divide la tabella (X, y) in addestramento (70%) e verifica interna (30%),
    addestra un `CloneSingolo`, compila in automatico `clone.info_addestramento`
    e applica il filtro di qualità:
    - Scarta il modello se emette sempre la stessa risposta su tutti i dati;
    - Scarta il modello se l'accuratezza sul 30% di test non supera la
      probabilità di indovinare buttando sempre la classe maggioritaria (`prob_caso`).
    """
    n = len(y)
    indici = list(range(n))
    random.Random(seme_modello).shuffle(indici)

    n_test = max(4, int(round(n * quota_test)))
    indici_train = indici[: n - n_test]
    indici_test = indici[n - n_test :]

    clone = CloneSingolo(seme=seme_modello)
    clone.addestra(X[indici_train], y[indici_train])

    # Calcolo accuratezza sul 30% di test interno
    pred_test = clone.predici_array(X[indici_test])
    acc_test = float(np.mean(pred_test == y[indici_test]))

    # Probabilità casuale (quota della classe maggioritaria nel batch)
    quota_0 = float(np.mean(y == 0))
    prob_caso = max(quota_0, 1.0 - quota_0)

    # Controllo risposte costanti (scarta anche eventuali falsi 100% monotoni)
    pred_tutte = clone.predici_array(X)
    tutte_uguali = len(set(pred_tutte.tolist())) <= 1

    if tutte_uguali:
        valido = False
        motivo = "scartato (risposte tutte uguali)"
    elif acc_test <= prob_caso:
        valido = False
        motivo = f"scartato (acc {acc_test:.1%} <= caso {prob_caso:.1%})"
    else:
        valido = True
        motivo = "valido"

    # Salva in un solo punto i riepiloghi utili per stampare la struttura del consiglio
    clone.info_addestramento = {
        "batch": list(nomi_batch) if nomi_batch is not None else [],
        "n_totale": n,
        "n_train": len(indici_train),
        "n_test": len(indici_test),
        "acc_test": acc_test,
        "prob_caso": prob_caso,
    }

    return {
        "valido": valido,
        "clone": clone,
        "acc_test": acc_test,
        "prob_caso": prob_caso,
        "motivo": motivo,
    }


def unisci_tabelle(lista_tabelle):
    """Unisce le righe X e le risposte y di più batch in un'unica tabella."""
    tutte_X = []
    tutte_y = []
    for elemento in lista_tabelle:
        for riga in elemento["X"]:
            tutte_X.append(riga)
        for etichetta in elemento["y"]:
            tutte_y.append(int(etichetta))
    return np.array(tutte_X, dtype=float), np.array(tutte_y, dtype=int)


def preparatore_gara(batch_validi, parametri, quota_test, seme_round):
    """
    A partire dai batch validi accumulati finora, costruisce i due sfidanti:
    1. Comitato a gruppi casuali: divide gli N batch validi in ~sqrt(N) gruppi,
       addestra una Rete Neurale su ciascun gruppo tramite `selezionatore`
       ("secondo sfalcio") e unisce i promossi in votazione pesata.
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
        random.Random(seme_round).shuffle(indici)

        numero_gruppi = max(2, int(round(math.sqrt(n_validi))))
        gruppi = [[] for _ in range(numero_gruppi)]
        for pos in range(len(indici)):
            gruppi[pos % numero_gruppi].append(batch_validi[indici[pos]])

        cloni_promossi = []
        pesi_promossi = []
        scarti_secondo_sfalcio = 0

        for g in range(len(gruppi)):
            nomi_batch_g = [elem["nome"] for elem in gruppi[g]]
            X_gruppo, y_gruppo = unisci_tabelle(gruppi[g])
            esito_g = selezionatore(
                X_gruppo, y_gruppo, quota_test, seme_round + 100 + g, nomi_batch_g
            )
            if esito_g["valido"]:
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
    esito_unico = selezionatore(
        X_unito, y_unito, quota_test, seme_round + 500, nomi_tutti
    )

    if esito_unico["valido"]:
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
