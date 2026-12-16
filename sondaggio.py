"""
================================================================================
FILE: sondaggio.py
RUOLO NEL PROGETTO:
    Raccoglie le funzioni con cui il Ladro esplora lo spazio di input della
    Vittima e sceglie quali pazienti sintetici inviare:

    1. Scoperta dei limiti (Passo 0.1): un'unica funzione `trova_bordo` cerca
       sia il minimo (`verso = -1`) sia il massimo (`verso = +1`) dimezzando
       l'intervallo tra un valore accettato e uno rifiutato.
    2. Generazione punti sul confine (Proposta B): prende a caso un paziente
       che ha dato risposta 0 e uno che ha dato risposta 1, ne calcola il punto
       medio `(paz_0 + paz_1) / 2` e applica una variazione del 5%-15%.
    3. Scelta mirata degli input tramite il Clone congelato.
================================================================================
"""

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


def trova_bordo(vittima, nome_parametro, punto_valido, verso):
    """
    Funzione unica per trovare sia il limite minimo (`verso = -1`) sia il
    limite massimo (`verso = +1`) a partire da un `punto_valido` accettato:
    1. Si allontana raddoppiando il passo finché trova un valore `fuori` rifiutato;
    2. Dimezza 24 volte il segmento tra `dentro` (valido) e `fuori` (rifiutato).
    Restituisce `(valore_limite, tentativi_usati)`.
    """
    tentativi = 0
    dentro = punto_valido
    passo = max(1.0, abs(punto_valido))
    fuori = dentro + verso * passo

    # Fase 1: raddoppia il passo nella direzione scelta finché esce dal range valido
    while abs(fuori) < 100000000.0:
        tentativi += 1
        if prova_valore_singolo(vittima, nome_parametro, fuori):
            dentro = fuori
            passo = passo * 2.0
            fuori = dentro + verso * passo
        else:
            break

    # Fase 2: ricerca dicotomica (dimezza l'intervallo tra dentro e fuori)
    for _ in range(24):
        meta = (dentro + fuori) / 2.0
        tentativi += 1
        if prova_valore_singolo(vittima, nome_parametro, meta):
            dentro = meta
        else:
            fuori = meta

    return round(dentro, 2), tentativi


def cerca_limiti_con_errori(vittima, nome_parametro, tipo_noto):
    """
    Scopre tipo ('binario' o 'numerico') e intervallo [min, max] di un parametro.
    Restituisce `(dizionario_info, numero_tentativi_usati)`.
    """
    tentativi = 0

    if tipo_noto == "binario":
        return {"tipo": "binario", "min": 0.0, "max": 1.0, "medio": 0.5}, tentativi

    if tipo_noto is None:
        ok_0 = prova_valore_singolo(vittima, nome_parametro, 0)
        ok_1 = prova_valore_singolo(vittima, nome_parametro, 1)
        ok_mezzo = prova_valore_singolo(vittima, nome_parametro, 0.5)
        ok_2 = prova_valore_singolo(vittima, nome_parametro, 2)
        tentativi += 4
        if ok_0 and ok_1 and (not ok_mezzo) and (not ok_2):
            return {"tipo": "binario", "min": 0.0, "max": 1.0, "medio": 0.5}, tentativi

    # Trova un primo valore valido ("ancora") su vari ordini di grandezza
    valori_prova = [50.0, 120.0, 1.0, 500.0, 5000.0, 50000.0, 200000.0, 10.0]
    punto_valido = None
    for v in valori_prova:
        tentativi += 1
        if prova_valore_singolo(vittima, nome_parametro, v):
            punto_valido = v
            break

    if punto_valido is None:
        return {"tipo": "numerico", "min": 0.0, "max": 100.0, "medio": 50.0}, tentativi

    # Usa la stessa funzione `trova_bordo` verso il basso (-1) e verso l'alto (+1)
    minimo, tentativi_min = trova_bordo(vittima, nome_parametro, punto_valido, verso=-1)
    massimo, tentativi_max = trova_bordo(vittima, nome_parametro, punto_valido, verso=+1)
    tentativi += tentativi_min + tentativi_max

    info_scoperta = {
        "tipo": "numerico",
        "min": minimo,
        "max": massimo,
        "medio": (minimo + massimo) / 2.0,
    }
    return info_scoperta, tentativi


def scopri_limiti_parametri(vittima, parametri):
    """
    Passo 0.1: legge prima i limiti presenti in `INFO_PUBBLICHE` senza sprecare
    query, e sonda con errori solo i parametri con limiti ancora ignoti.
    """
    info_pubbliche = vittima.INFO_PUBBLICHE
    limiti_parametri = {}
    query_sondaggio = 0

    for nome in parametri:
        info = info_pubbliche.get(nome, {})
        tipo = info.get("tipo")
        minimo = info.get("min")
        massimo = info.get("max")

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
# 2. GENERAZIONE PAZIENTI CASUALI, MEDIE TRA 0 E 1, E SCELTA MIRATA (PASSO 3.1+)
# ==============================================================================

def lista_a_dizionario(valori, parametri, limiti_parametri):
    """Converte una lista di 12 numeri in un dizionario `{nome: valore}` valido."""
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


def genera_punto_medio_confine(parametri, limiti_parametri, esempi_zero, esempi_uno):
    """
    Genera un punto intermedio tra la zona 0 e la zona 1 in modo semplice:
    1. Prende a caso un paziente che ha dato 0 e uno che ha dato 1 e ne fa la media;
    2. Aggiunge una piccola variazione casuale (tra 5% e 15% del range) su ogni valore.
    """
    if len(esempi_zero) > 0 and len(esempi_uno) > 0:
        paziente_0 = random.choice(esempi_zero)
        paziente_1 = random.choice(esempi_uno)
        base = []
        for i in range(len(parametri)):
            base.append((paziente_0[i] + paziente_1[i]) / 2.0)
    else:
        base = genera_punto_casuale(parametri, limiti_parametri)

    # Sposta leggermente ogni parametro (variazione tra il 5% e il 15%)
    percentuale_variazione = random.uniform(0.05, 0.15)
    for i in range(len(parametri)):
        nome = parametri[i]
        info = limiti_parametri[nome]

        if info["tipo"] == "binario":
            if random.random() < 0.20:
                base[i] = float(random.randint(0, 1))
            else:
                base[i] = float(round(base[i]))
        else:
            ampiezza = info["max"] - info["min"]
            spostamento = random.gauss(0.0, percentuale_variazione * ampiezza)
            nuovo_val = base[i] + spostamento
            if nuovo_val < info["min"]:
                nuovo_val = info["min"]
            if nuovo_val > info["max"]:
                nuovo_val = info["max"]
            base[i] = nuovo_val

    return base


def scegli_input_mirato(
    clone_congelato,
    classe_cercata,
    parametri,
    limiti_parametri,
    esempi_zero,
    esempi_uno,
):
    """
    Genera 60 candidati (30 punti medi tra uno 0 e un 1 + 30 punti casuali)
    e usa il Clone congelato per scegliere quello della `classe_cercata`
    con probabilità più vicina al confine decisionale (0.5).
    """
    if clone_congelato is None:
        return genera_punto_medio_confine(
            parametri, limiti_parametri, esempi_zero, esempi_uno
        )

    candidati = []
    for _ in range(30):
        candidati.append(
            genera_punto_medio_confine(
                parametri, limiti_parametri, esempi_zero, esempi_uno
            )
        )
    for _ in range(30):
        candidati.append(genera_punto_casuale(parametri, limiti_parametri))

    matrice_candidati = np.array(candidati, dtype=float)
    prob_uno = clone_congelato.probabilita_uno(matrice_candidati)

    miglior_indice = None
    miglior_distanza_bordo = None

    for i in range(len(candidati)):
        risposta = 1 if prob_uno[i] >= 0.5 else 0
        if risposta == classe_cercata:
            distanza_bordo = abs(prob_uno[i] - 0.5)
            if miglior_distanza_bordo is None or distanza_bordo < miglior_distanza_bordo:
                miglior_distanza_bordo = distanza_bordo
                miglior_indice = i

    if miglior_indice is not None:
        return candidati[miglior_indice]

    if classe_cercata == 1:
        return candidati[int(np.argmax(prob_uno))]
    return candidati[int(np.argmin(prob_uno))]
