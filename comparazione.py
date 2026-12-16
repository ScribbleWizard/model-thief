"""
================================================================================
FILE: comparazione.py
RUOLO NEL PROGETTO:
    Analizza e visualizza la qualità del Clone estratto dal Ladro rispetto alla
    Vittima originale, salvando ogni esecuzione in una sottocartella dedicata
    `output/run_1/`, `output/run_2/`, ... così da non sovrascrivere le run precedenti:

    1. Classifica automatica dei 12 parametri (`calcola_influenza_parametri`);
    2. Mappe decisionali 2D sovrapposte (`disegna_mappe_2d` -> `confronto_mappe_2d.png`);
    3. Curva di fedeltà (`disegna_curva_fedelta` -> `curva_fedelta.png`);
    4. Riepilogo stampato in console (`stampa_riepilogo_console`) con sessioni,
       struttura del modello/comitato, classifica parametri, risultati e commento.
================================================================================
"""

import os
import matplotlib

# Usa il backend non interattivo "Agg" (visto a Lezione 6) per salvare i file PNG
# in modo affidabile su qualunque terminale o sistema operativo.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


def prendi_influenza(voce):
    """Restituisce il valore di influenza per ordinare la classifica dei parametri."""
    return voce["influenza"]


def calcola_influenza_parametri(ladro, risultati_finali):
    """
    Stima l'influenza di ciascuno dei 12 parametri scorrendone i valori dal
    minimo al massimo su un campione di pazienti e contando in quale percentuale
    di casi la variazione fa scattare un cambio di risposta 0 <-> 1.
    """
    matrice_test = risultati_finali["X"]
    limiti = risultati_finali["limiti_parametri"]
    parametri = ladro.parametri

    n_campioni = min(40, len(matrice_test))
    campione = matrice_test[:n_campioni]

    classifica = []
    for indice_param in range(len(parametri)):
        nome = parametri[indice_param]
        info = limiti[nome]
        valori_test = [0.0, 1.0] if info["tipo"] == "binario" else list(np.linspace(info["min"], info["max"], 8))

        cambi_risposta = 0
        for riga in range(n_campioni):
            risposte_osservate = set()
            for valore in valori_test:
                copia_riga = list(campione[riga])
                copia_riga[indice_param] = float(valore)
                risposta = int(ladro.modello_attivo.predici_array(np.array([copia_riga]))[0])
                risposte_osservate.add(risposta)

            if len(risposte_osservate) > 1:
                cambi_risposta += 1

        classifica.append(
            {
                "nome": nome,
                "tipo": info["tipo"],
                "min": info["min"],
                "max": info["max"],
                "influenza": (cambi_risposta / n_campioni) * 100.0,
            }
        )

    classifica.sort(key=prendi_influenza, reverse=True)
    return classifica


def scegli_tre_parametri_continui(classifica):
    """Estrae i primi 3 parametri numerici continui (1, 2, 3) per le coppie 1-2, 1-3, 2-3."""
    scelti = []
    for voce in classifica:
        if voce["tipo"] == "numerico":
            scelti.append(voce["nome"])
            if len(scelti) == 3:
                break
    return scelti


def genera_commento_finale(accuratezza_test_12d, percentuali_mappe_2d, tre_parametri):
    """Prepara il commento testuale inserito sotto le mappe 2D e stampato in console."""
    media_2d = sum(percentuali_mappe_2d) / len(percentuali_mappe_2d)
    acc_12d_perc = accuratezza_test_12d * 100.0

    return (
        f"Commento risultati: sui pazienti completi a 12 parametri del batch di validazione finale, "
        f"il Clone riproduce la Vittima nel {acc_12d_perc:.1f}% dei casi.\n"
        f"Nelle 3 mappe 2D (passando solo le coppie tra '{tre_parametri[0]}', '{tre_parametri[1]}' "
        f"e '{tre_parametri[2]}' e lasciando a ciascun modello le proprie medie per gli altri 10 campi), "
        f"la concordanza media è del {media_2d:.1f}% "
        f"({percentuali_mappe_2d[0]:.1f}%, {percentuali_mappe_2d[1]:.1f}%, {percentuali_mappe_2d[2]:.1f}%)."
    )


def disegna_mappe_2d(vittima, ladro, risultati_finali, tre_parametri, cartella_output):
    """
    Disegna 3 mappe decisionali 2D affiancate e sovrapposte sulle coppie (1-2, 1-3, 2-3)
    usando nomi di colori base e interrogando Vittima e Clone solo sui 2 parametri del grafico.
    """
    limiti = risultati_finali["limiti_parametri"]
    coppie = [
        ("Coppia 1-2", tre_parametri[0], tre_parametri[1]),
        ("Coppia 1-3", tre_parametri[0], tre_parametri[2]),
        ("Coppia 2-3", tre_parametri[1], tre_parametri[2]),
    ]

    risoluzione = 40
    fig, assi = plt.subplots(1, 3, figsize=(17, 6.2))
    fig.suptitle(
        "Confronto Mappe Decisionali 2D: Vittima (SVM) vs Clone (Rete Neurale)",
        fontsize=14,
        fontweight="bold",
    )

    colori_mappa = matplotlib.colors.ListedColormap(
        ["lightblue", "lightsalmon", "plum", "khaki"]
    )
    norm_mappa = matplotlib.colors.BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], colori_mappa.N)

    percentuali_successo = []

    for indice, (etichetta_coppia, param_x, param_y) in enumerate(coppie):
        ax = assi[indice]
        valori_x = np.linspace(limiti[param_x]["min"], limiti[param_x]["max"], risoluzione)
        valori_y = np.linspace(limiti[param_y]["min"], limiti[param_y]["max"], risoluzione)

        mappa_vittima = np.zeros((risoluzione, risoluzione), dtype=int)
        mappa_clone = np.zeros((risoluzione, risoluzione), dtype=int)
        mappa_confronto = np.zeros((risoluzione, risoluzione), dtype=int)

        uguali = 0
        for riga in range(risoluzione):
            for colonna in range(risoluzione):
                paziente_2d = {param_x: float(valori_x[colonna]), param_y: float(valori_y[riga])}
                risposta_vittima = vittima.predici(paziente_2d)
                risposta_clone = ladro.predici(paziente_2d)

                mappa_vittima[riga, colonna] = risposta_vittima
                mappa_clone[riga, colonna] = risposta_clone

                if risposta_vittima == risposta_clone:
                    uguali += 1
                    mappa_confronto[riga, colonna] = 0 if risposta_vittima == 0 else 1
                elif risposta_vittima == 0 and risposta_clone == 1:
                    mappa_confronto[riga, colonna] = 2
                else:
                    mappa_confronto[riga, colonna] = 3

        perc_successo = (uguali / (risoluzione * risoluzione)) * 100.0
        percentuali_successo.append(perc_successo)

        ax.pcolormesh(valori_x, valori_y, mappa_confronto, cmap=colori_mappa, norm=norm_mappa, shading="auto")

        if np.min(mappa_vittima) != np.max(mappa_vittima):
            ax.contour(valori_x, valori_y, mappa_vittima, levels=[0.5], colors=["darkblue"], linewidths=2.2, linestyles="solid")
        if np.min(mappa_clone) != np.max(mappa_clone):
            ax.contour(valori_x, valori_y, mappa_clone, levels=[0.5], colors=["red"], linewidths=2.2, linestyles="dashed")

        ax.set_title(f"{etichetta_coppia} | Successo: {perc_successo:.1f}%", fontsize=11)
        ax.set_xlabel(param_x)
        ax.set_ylabel(param_y)

    elementi_legenda = [
        Patch(facecolor="lightblue", edgecolor="gray", label="Concordi su 0"),
        Patch(facecolor="lightsalmon", edgecolor="gray", label="Concordi su 1"),
        Patch(facecolor="plum", edgecolor="gray", label="Errore (Vittima=0, Clone=1)"),
        Patch(facecolor="khaki", edgecolor="gray", label="Errore (Vittima=1, Clone=0)"),
        Line2D([0], [0], color="darkblue", lw=2.2, linestyle="solid", label="Confine Vittima"),
        Line2D([0], [0], color="red", lw=2.2, linestyle="dashed", label="Confine Clone"),
    ]
    fig.legend(handles=elementi_legenda, loc="upper center", bbox_to_anchor=(0.5, 0.91), ncol=6, fontsize=9)

    commento = genera_commento_finale(risultati_finali["accuratezza"], percentuali_successo, tre_parametri)
    fig.text(
        0.5,
        0.02,
        commento,
        ha="center",
        va="bottom",
        fontsize=9.5,
        bbox={"boxstyle": "round,pad=0.5", "facecolor": "whitesmoke", "edgecolor": "gray"},
    )

    plt.tight_layout(rect=[0.0, 0.11, 1.0, 0.85])
    percorso_mappa = os.path.join(cartella_output, "confronto_mappe_2d.png")
    plt.savefig(percorso_mappa, dpi=150)
    plt.close(fig)

    return percorso_mappa, commento


def disegna_curva_fedelta(risultati_finali, soglia_stop, cartella_output):
    """Salva il grafico della fedeltà del Clone al crescere delle query effettuate."""
    storia = risultati_finali["storia_fedelta"]
    if len(storia) == 0:
        return None

    query = [passo["query_totali"] for passo in storia]
    acc_fresca = [passo["acc_batch_fresco"] * 100.0 for passo in storia]
    acc_validazione = [passo["acc_validazione"] * 100.0 for passo in storia]

    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    ax.plot(query, acc_fresca, marker="o", linewidth=1.8, color="blue", label="Accuratezza su batch fresco (confine)")
    ax.plot(query, acc_validazione, marker="s", linewidth=2.2, color="green", label="Accuratezza su validazione fissa")
    ax.axhline(soglia_stop * 100.0, color="red", linestyle="--", linewidth=1.5, label=f"Soglia stop ({soglia_stop * 100:.0f}%)")
    ax.scatter(
        [risultati_finali["query_attacco"]],
        [risultati_finali["accuratezza"] * 100.0],
        color="purple",
        s=90,
        zorder=5,
        label=f"Validazione finale ({risultati_finali['accuratezza'] * 100:.1f}%)",
    )

    ax.set_title("Fedeltà del Clone al crescere delle interrogazioni alla Vittima")
    ax.set_xlabel("Numero di query di attacco effettuate")
    ax.set_ylabel("Fedeltà / Accuratezza (%)")
    ax.set_ylim(0, 105)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower right")

    plt.tight_layout()
    percorso_curva = os.path.join(cartella_output, "curva_fedelta.png")
    plt.savefig(percorso_curva, dpi=150)
    plt.close(fig)

    return percorso_curva


def stampa_membri(modello):
    """Stampa in console i dettagli dei singoli membri di un modello o comitato."""
    mostra_peso = len(modello.cloni) > 1
    for indice, clone in enumerate(modello.cloni):
        info = clone.info_addestramento
        nomi_batch = ", ".join(info.get("batch", []))
        testo_peso = f"peso voto {modello.pesi[indice] * 100:.1f}% | " if mostra_peso else ""
        print(
            f"  - Membro {indice + 1}: dati totali {info.get('n_totale', '?')} "
            f"(train {info.get('n_train', '?')}, test {info.get('n_test', '?')}) | "
            f"acc interna {info.get('acc_test', 0.0) * 100:.1f}% "
            f"(caso {info.get('prob_caso', 0.0) * 100:.1f}%) | "
            f"{testo_peso}batch [{nomi_batch}]"
        )


def stampa_riepilogo_console(ladro, risultati_finali, classifica, tre_parametri, commento):
    """Stampa in console il riepilogo completo della simulazione (senza file di testo)."""
    tot_0 = 0
    tot_1 = 0
    for tabella in ladro.tabelle_vittima:
        tot_0 += int(np.sum(tabella["y"] == 0))
        tot_1 += int(np.sum(tabella["y"] == 1))

    risposte_vittima = risultati_finali["y_vittima"]
    risposte_clone = risultati_finali["y_clone"]
    totale = len(risposte_vittima)
    entrambi_0 = int(np.sum((risposte_vittima == 0) & (risposte_clone == 0)))
    entrambi_1 = int(np.sum((risposte_vittima == 1) & (risposte_clone == 1)))
    vittima_0_clone_1 = int(np.sum((risposte_vittima == 0) & (risposte_clone == 1)))
    vittima_1_clone_0 = int(np.sum((risposte_vittima == 1) & (risposte_clone == 0)))
    concordi = entrambi_0 + entrambi_1

    tot_addestramento = tot_0 + tot_1
    campioni_validazione = len(risultati_finali["y_vittima"])

    print("\n" + "=" * 70)
    print("RIEPILOGO SIMULAZIONE - LADRO DI MODELLI")
    print("=" * 70)
    print(f"Seme casuale                 : {risultati_finali.get('seme', ladro.seme)}")
    print(
        f"Query sondaggio limiti       : {ladro.query_sondaggio} "
        f"(scoperta range min/max dei parametri)"
    )
    print(
        f"Query attacco (al modello)   : {ladro.query_attacco} "
        f"({tot_addestramento} addestramento [0: {tot_0}, 1: {tot_1}] + {campioni_validazione} validazione)"
    )
    print(f"Batch promossi               : {len(ladro.batch_validi)} su {len(ladro.tabelle_vittima) - 1} valutati")
    print(f"Sessioni con modello attivo  : {len(ladro.storia_fedelta)}")

    print("\n--- 1. Sessioni di attacco ---")
    for sessione in ladro.storia_fedelta:
        avvisi = []
        if sessione.get("batch_scartato"):
            avvisi.append(f"SCARTO batch {sessione['batch_scartato']}")
        if sessione["strategia"].startswith("rollback_git"):
            avvisi.append("SCARTO nuovi modelli")
        testo_scarto = f"  <-- [{', '.join(avvisi)}]" if avvisi else ""
        print(
            f"  Sessione {sessione['sessione']:2d} | Query: {sessione['query_totali']:4d} | "
            f"Batch fresco: {sessione['acc_batch_fresco'] * 100:5.1f}% | "
            f"Validazione fissa: {sessione['acc_validazione'] * 100:5.1f}% | "
            f"Strategia: {sessione['strategia']}{testo_scarto}"
        )

    print("\n--- 2. Modello vincitore e Comitato ---")
    attivo = ladro.modello_attivo
    if attivo is not None:
        print(f"Modello finale attivo: {attivo.strategia} (membri: {len(attivo.cloni)})")
        stampa_membri(attivo)

    comitato = ladro.ultimo_comitato_gara
    if comitato is not None and comitato is not attivo:
        print(f"Ultimo comitato in gara: {comitato.strategia} (membri: {len(comitato.cloni)})")
        stampa_membri(comitato)

    print("\n--- 3. Classifica dei 12 parametri ---")
    for indice, voce in enumerate(classifica):
        print(
            f"  {indice + 1:2d}. {voce['nome']:25s} ({voce['tipo']:8s}) "
            f"[{voce['min']:.1f}, {voce['max']:.1f}] -> influenza {voce['influenza']:.1f}%"
        )
    print(f"Parametri scelti per le mappe 2D: 1) {tre_parametri[0]}, 2) {tre_parametri[1]}, 3) {tre_parametri[2]}")

    print("\n--- 4. Risultati sul batch di validazione finale ---")
    print(f"Strategia finale              : {risultati_finali['strategia_finale']}")
    print(f"Accordo complessivo           : {concordi}/{totale} ({(concordi / totale) * 100:.1f}%)")
    print(f"Concordi su 0 / su 1          : {entrambi_0} / {entrambi_1}")
    print(f"Disaccordi (V=0,C=1 / V=1,C=0): {vittima_0_clone_1} / {vittima_1_clone_0}")

    print("\nPrime 10 interrogazioni del batch di validazione finale:")
    for indice in range(min(10, totale)):
        paziente = risultati_finali["pazienti"][indice]
        esito_str = "OK" if risposte_vittima[indice] == risposte_clone[indice] else "ERRORE"
        print(
            f"  #{indice + 1:2d} | Age={paziente['age']:5.1f} | EF={paziente['ejection_fraction']:4.1f} | "
            f"Creat={paziente['serum_creatinine']:4.2f} | Vittima={risposte_vittima[indice]} | "
            f"Clone={risposte_clone[indice]} -> {esito_str}"
        )

    print("\n" + commento)
    print("=" * 70 + "\n")


def prepara_cartella_run(cartella_base):
    """Crea e restituisce la prossima sottocartella libera (`run_1`, `run_2`, ...)."""
    os.makedirs(cartella_base, exist_ok=True)
    numero = 1
    while os.path.exists(os.path.join(cartella_base, f"run_{numero}")):
        numero += 1
    cartella_run = os.path.join(cartella_base, f"run_{numero}")
    os.makedirs(cartella_run, exist_ok=True)
    return cartella_run


def esegui_comparazione(vittima, ladro, risultati_finali, cartella_output=None):
    """Coordina l'analisi finale, salva i 2 grafici PNG e stampa il riepilogo in console."""
    if cartella_output is None:
        cartella_output = prepara_cartella_run("output")
    else:
        os.makedirs(cartella_output, exist_ok=True)

    classifica = calcola_influenza_parametri(ladro, risultati_finali)
    tre_parametri = scegli_tre_parametri_continui(classifica)

    percorso_mappe, commento = disegna_mappe_2d(
        vittima, ladro, risultati_finali, tre_parametri, cartella_output
    )
    percorso_curva = disegna_curva_fedelta(
        risultati_finali, ladro.soglia_stop, cartella_output
    )
    stampa_riepilogo_console(
        ladro, risultati_finali, classifica, tre_parametri, commento
    )

    return {
        "percorso_mappe": percorso_mappe,
        "percorso_curva": percorso_curva,
    }
