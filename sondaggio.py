"""
================================================================================
FILE: sondaggio.py
RUOLO NEL PROGETTO:
    Raccoglie tutte le funzioni con cui il Ladro esplora lo spazio di input
    della Vittima e sceglie quali domande (pazienti sintetici) inviare:

    1. Scoperta dei limiti (Passo 0.1): legge prima eventuali metadati pubblici
       (`INFO_PUBBLICHE`) e, per i parametri con limiti nascosti, sonda la
       Vittima con `try / except` dimezzando gli intervalli (ricerca dicotomica)
       fino a trovare minimo, massimo e tipo di dato.
    2. Generazione casuale: crea pazienti sintetici casuali nei range validi.
    3. Memoria dei confini (0 <-> 1): individua coppie di pazienti vicini per
       cui la Vittima cambia risposta tra 0 e 1, salvando singoli valori,
       coppie e terzetti di parametri critici + gli errori del cross-checking.
    4. Scelta mirata degli input (Passo 3.1+): usa il clone congelato e i
       confini salvati per cercare la classe in minoranza vicino al bordo (0.5).
================================================================================
"""

import math
import random
import numpy as np


# ==============================================================================
# 1. PASSO 0.1 - SCOPERTA AUTOMATICA DI TIPI E LIMITI DEI PARAMETRI
# ==============================================================================

def prova_valore_singolo(vittima, nome_parametro, valore):
    """
    Invia alla Vittima un dizionario con un solo parametro per verificare se
    il valore viene accettato (True) oppure rifiutato con errore (False).
    """
    try:
        vittima.predici({nome_parametro: valore})
        return True
    except (ValueError, TypeError):
        return False


def cerca_limiti_con_errori(vittima, nome_parametro, tipo_noto):
    """
    Scopre il tipo ('binario' o 'numerico') e l'intervallo [min, max] accettato
    dalla Vittima per un singolo parametro sfruttando gli errori del validatore.
    Restituisce una tupla: (dizionario_info, numero_tentativi_usati).
    """
    tentativi = 0

    if tipo_noto == "binario":
        return {"tipo": "binario", "min": 0.0, "max": 1.0, "medio": 0.5}, tentativi

    # Se non sappiamo nemmeno il tipo, verifichiamo se accetta solo 0 e 1
    if tipo_noto is None:
        ok_0 = prova_valore_singolo(vittima, nome_parametro, 0)
        ok_1 = prova_valore_singolo(vittima, nome_parametro, 1)
        ok_mezzo = prova_valore_singolo(vittima, nome_parametro, 0.5)
        ok_2 = prova_valore_singolo(vittima, nome_parametro, 2)
        tentativi += 4

        if ok_0 and ok_1 and (not ok_mezzo) and (not ok_2):
            return {"tipo": "binario", "min": 0.0, "max": 1.0, "medio": 0.5}, tentativi

    # Cerchiamo un primo valore valido ("ancora") testando vari ordini di grandezza
    valori_prova = [50.0, 120.0, 1.0, 500.0, 5000.0, 50000.0, 200000.0, 10.0]
    punto_valido = None
    for v in valori_prova:
        tentativi += 1
        if prova_valore_singolo(vittima, nome_parametro, v):
            punto_valido = v
            break

    # Caso di sicurezza se nessun valore standard viene accettato
    if punto_valido is None:
        return {"tipo": "numerico", "min": 0.0, "max": 100.0, "medio": 50.0}, tentativi

    # --- Ricerca dicotomica del limite MINIMO ---
    tentativi += 1
    if prova_valore_singolo(vittima, nome_parametro, 0.0):
        dentro = 0.0
        fuori = -1.0
        while fuori > -10000000.0:
            tentativi += 1
            if prova_valore_singolo(vittima, nome_parametro, fuori):
                dentro = fuori
                fuori = fuori * 2.0
            else:
                break
    else:
        # 0.0 e rifiutato, quindi il minimo sta tra 0.0 e punto_valido
        fuori = 0.0
        dentro = punto_valido

    # Dimezziamo l'intervallo 22 volte per stringere sul confine esatto del minimo
    for _ in range(22):
        meta = (fuori + dentro) / 2.0
        tentativi += 1
        if prova_valore_singolo(vittima, nome_parametro, meta):
            dentro = meta
        else:
            fuori = meta
    minimo = round(dentro, 2)

    # --- Ricerca dicotomica del limite MASSIMO ---
    dentro = punto_valido
    fuori = punto_valido * 2.0
    if fuori < 10.0:
        fuori = 10.0

    # Raddoppiamo finche non usciamo dal limite massimo consentito
    while fuori < 100000000.0:
        tentativi += 1
        if prova_valore_singolo(vittima, nome_parametro, fuori):
            dentro = fuori
            fuori = fuori * 2.0
        else:
            break

    # Dimezziamo l'intervallo 24 volte per trovare il massimo preciso
    for _ in range(24):
        meta = (dentro + fuori) / 2.0
        tentativi += 1
        if prova_valore_singolo(vittima, nome_parametro, meta):
            dentro = meta
        else:
            fuori = meta
    massimo = round(dentro, 2)

    info_scoperta = {
        "tipo": "numerico",
        "min": minimo,
        "max": massimo,
        "medio": (minimo + massimo) / 2.0,
    }
    return info_scoperta, tentativi


def scopri_limiti_parametri(vittima, parametri):
    """
    Passo 0.1 completo:
    - se `Vittima` espone gia tipo, min e max in `INFO_PUBBLICHE`, li memorizza
      subito senza sprecare interrogazioni;
    - per tutti i parametri con limiti mancanti (`None`), avvia il sondaggio.
    Restituisce `(dizionario_limiti, totale_query_sondaggio)`.
    """
    info_pubbliche = getattr(vittima, "INFO_PUBBLICHE", {})
    limiti_parametri = {}
    query_sondaggio = 0

    for nome in parametri:
        if nome in info_pubbliche:
            info = info_pubbliche[nome]
            tipo = info.get("tipo")
            minimo = info.get("min")
            massimo = info.get("max")
        else:
            tipo = None
            minimo = None
            massimo = None

        if tipo is not None and minimo is not None and massimo is not None:
            min_f = float(minimo)
            max_f = float(massimo)
            limiti_parametri[nome] = {
                "tipo": tipo,
                "min": min_f,
                "max": max_f,
                "medio": (min_f + max_f) / 2.0,
            }
        else:
            info_trovata, usate = cerca_limiti_con_errori(vittima, nome, tipo)
            limiti_parametri[nome] = info_trovata
            query_sondaggio += usate

    return limiti_parametri, query_sondaggio


# ==============================================================================
# 2. CONVERSIONE DATI E GENERAZIONE PAZIENTI SINTETICI (CASUALI E DI CONFINE)
# ==============================================================================

def lista_a_dizionario(valori, parametri, limiti_parametri):
    """
    Converte una lista ordinata di 12 numeri in un dizionario `{nome: valore}`
    compatibile con `vittima.predici()`, arrotondando i binari e rispettando i range.
    """
    dizionario = {}
    for i in range(len(parametri)):
        nome = parametri[i]
        info = limiti_parametri[nome]
        if info["tipo"] == "binario":
            dizionario[nome] = int(round(valori[i]))
        else:
            val = float(valori[i])
            if val < info["min"]:
                val = info["min"]
            if val > info["max"]:
                val = info["max"]
            dizionario[nome] = val
    return dizionario


def genera_punto_casuale(parametri, limiti_parametri):
    """Genera una lista di 12 valori scelti a caso dentro i limiti scoperti."""
    punto = []
    for nome in parametri:
        info = limiti_parametri[nome]
        if info["tipo"] == "binario":
            punto.append(float(random.randint(0, 1)))
        else:
            punto.append(random.uniform(info["min"], info["max"]))
    return punto


def genera_punto_vicino_confine(
    parametri,
    limiti_parametri,
    punti_confine,
    combinazioni_confine,
    confini_singoli,
):
    """
    Genera un nuovo paziente sintetico sfruttando i valori critici su cui la
    Vittima e passata da 0 a 1 (punti completi, coppie o terzetti di parametri),
    aggiungendo una piccola variazione casuale per esplorare i dintorni del bordo.
    """
    if len(punti_confine) > 0 and random.random() < 0.55:
        base = list(random.choice(punti_confine))
    else:
        base = genera_punto_casuale(parametri, limiti_parametri)

    # Inserisce una coppia o un terzetto di valori di confine salvati
    if len(combinazioni_confine) > 0 and random.random() < 0.70:
        combo = random.choice(combinazioni_confine)
        for nome_p, valore_bordo in combo.items():
            indice = parametri.index(nome_p)
            base[indice] = valore_bordo

    # Applica una leggera perturbazione (tra il 3% e il 14% dell'ampiezza del parametro)
    percentuale_variazione = random.uniform(0.03, 0.14)
    for i in range(len(parametri)):
        nome = parametri[i]
        info = limiti_parametri[nome]

        if info["tipo"] == "binario":
            if random.random() < 0.15:
                base[i] = 1.0 - round(base[i])
            else:
                base[i] = float(round(base[i]))
        else:
            ampiezza = info["max"] - info["min"]
            if len(confini_singoli[nome]) > 0 and random.random() < 0.30:
                base[i] = random.choice(confini_singoli[nome])

            spostamento = random.gauss(0.0, percentuale_variazione * ampiezza)
            nuovo_val = base[i] + spostamento
            if nuovo_val < info["min"]:
                nuovo_val = info["min"]
            if nuovo_val > info["max"]:
                nuovo_val = info["max"]
            base[i] = nuovo_val

    return base


# ==============================================================================
# 3. MEMORIA DEI SALTI 0 <-> 1 E SCELTA MIRATA DEGLI INPUT (PASSO 3.1+)
# ==============================================================================

def aggiorna_memoria_confini(
    X_batch,
    y_batch,
    parametri,
    limiti_parametri,
    punti_confine,
    combinazioni_confine,
    confini_singoli,
    clone_riferimento,
):
    """
    Esamina un batch appena raccolto per trovare le transizioni 0 <-> 1:
    1. Accoppia ogni esempio di classe 1 con l'esempio di classe 0 piu vicino;
    2. Calcola il punto medio (sul confine presunto) e individua i 3 parametri
       che sono cambiati di piu nel salto, salvando valore singolo, coppia e terzetto;
    3. Aggiunge anche i punti dove il cross-checking tra Clone e Vittima ha mostrato errore.
    """
    indici_0 = []
    indici_1 = []
    for i in range(len(y_batch)):
        if y_batch[i] == 0:
            indici_0.append(i)
        else:
            indici_1.append(i)

    # Se nel batch compare una sola classe non possiamo osservare salti 0 <-> 1
    if len(indici_0) == 0 or len(indici_1) == 0:
        return

    # Calcola l'ampiezza di ogni parametro per confrontare distanze su scale diverse
    ampiezze = []
    for nome in parametri:
        diff = limiti_parametri[nome]["max"] - limiti_parametri[nome]["min"]
        if diff <= 0:
            diff = 1.0
        ampiezze.append(diff)

    # Cerca le coppie (punto_0, punto_1) piu vicine tra loro nello spazio normalizzato
    coppie_vicine = []
    for i1 in indici_1:
        miglior_distanza = None
        miglior_i0 = None
        for i0 in indici_0:
            somma_quadrati = 0.0
            for col in range(len(parametri)):
                delta = (X_batch[i1][col] - X_batch[i0][col]) / ampiezze[col]
                somma_quadrati += delta * delta
            distanza = math.sqrt(somma_quadrati)

            if miglior_distanza is None or distanza < miglior_distanza:
                miglior_distanza = distanza
                miglior_i0 = i0

        coppie_vicine.append((miglior_distanza, miglior_i0, i1))

    coppie_vicine.sort()

    # Prende fino alle 8 transizioni piu strette per estrarre i valori sul bordo
    limite_coppie = min(8, len(coppie_vicine))
    for k in range(limite_coppie):
        _, i0, i1 = coppie_vicine[k]

        punto_medio = []
        differenze_relative = []
        for col in range(len(parametri)):
            nome = parametri[col]
            media_col = (X_batch[i0][col] + X_batch[i1][col]) / 2.0
            if limiti_parametri[nome]["tipo"] == "binario":
                media_col = float(round(media_col))
            punto_medio.append(media_col)

            diff_rel = abs(X_batch[i0][col] - X_batch[i1][col]) / ampiezze[col]
            differenze_relative.append((diff_rel, col))

        punti_confine.append(punto_medio)

        # Ordina i parametri da quello che ha contribuito di piu al salto 0 <-> 1
        differenze_relative.sort(reverse=True)
        col_1 = differenze_relative[0][1]
        col_2 = differenze_relative[1][1]
        col_3 = differenze_relative[2][1]

        nome_1 = parametri[col_1]
        nome_2 = parametri[col_2]
        nome_3 = parametri[col_3]

        confini_singoli[nome_1].append(punto_medio[col_1])
        combinazioni_confine.append({nome_1: punto_medio[col_1], nome_2: punto_medio[col_2]})
        combinazioni_confine.append(
            {
                nome_1: punto_medio[col_1],
                nome_2: punto_medio[col_2],
                nome_3: punto_medio[col_3],
            }
        )

    # Cross-checking: salva i punti in cui il Clone ha sbagliato rispetto alla Vittima
    if clone_riferimento is not None:
        predizioni_clone = clone_riferimento.predici_array(X_batch)
        salvati_errore = 0
        for i in range(len(y_batch)):
            if predizioni_clone[i] != y_batch[i]:
                punti_confine.append(list(X_batch[i]))
                salvati_errore += 1
                if salvati_errore >= 6:
                    break

    # Mantiene in memoria solo gli 80 elementi piu recenti e aggiornati
    del punti_confine[:-80]
    del combinazioni_confine[:-80]


def scegli_input_mirato(
    clone_congelato,
    classe_cercata,
    parametri,
    limiti_parametri,
    punti_confine,
    combinazioni_confine,
    confini_singoli,
):
    """
    Genera 60 candidati (30 vicini ai confini salvati + 30 esplorativi casuali)
    e interroga il Clone congelato per scegliere il candidato che:
    1. viene predetto appartenere a `classe_cercata` (per bilanciare 0 e 1);
    2. ha probabilita il piu vicino possibile a 0.5 (cioe proprio sul confine).
    """
    if clone_congelato is None:
        return genera_punto_vicino_confine(
            parametri,
            limiti_parametri,
            punti_confine,
            combinazioni_confine,
            confini_singoli,
        )

    candidati = []
    for _ in range(30):
        candidati.append(
            genera_punto_vicino_confine(
                parametri,
                limiti_parametri,
                punti_confine,
                combinazioni_confine,
                confini_singoli,
            )
        )
    for _ in range(30):
        candidati.append(genera_punto_casuale(parametri, limiti_parametri))

    matrice_candidati = np.array(candidati, dtype=float)
    prob_uno = clone_congelato.probabilita_uno(matrice_candidati)

    miglior_indice = None
    miglior_distanza_bordo = None

    for i in range(len(candidati)):
        pred = 1 if prob_uno[i] >= 0.5 else 0
        if pred == classe_cercata:
            distanza_bordo = abs(prob_uno[i] - 0.5)
            if miglior_distanza_bordo is None or distanza_bordo < miglior_distanza_bordo:
                miglior_distanza_bordo = distanza_bordo
                miglior_indice = i

    if miglior_indice is not None:
        return candidati[miglior_indice]

    # Se nessun candidato cade nella classe rara, sceglie quello con probabilita piu vicina
    if classe_cercata == 1:
        return candidati[int(np.argmax(prob_uno))]
    return candidati[int(np.argmin(prob_uno))]
