"""
================================================================================
FILE: comparazione.py
RUOLO NEL PROGETTO:
    Analizza e visualizza la qualità del Clone estratto dal Ladro rispetto alla
    Vittima originale:

    1. Classifica automatica dei 12 parametri: misura quanto ciascun parametro
       fa cambiare decisione al modello e li ordina dal più significativo (1)
       al meno significativo (12).
    2. Tabelle a terminale: mostra la graduatoria dei parametri, il riepilogo
       delle concordanze/errori sul batch supplementare finale e un estratto
       delle interrogazioni.
    3. Mappe decisionali 2D sovrapposte (`mappe_2d` -> `confronto_mappe_2d.png`):
       prende i 3 parametri continui più significativi (1, 2, 3), costruisce le
       3 coppie (1-2, 1-3, 2-3) e interroga Vittima e Clone passando SOLO i 2
       parametri del grafico, sovrapponendo zone di accordo/errore, curve di
       separazione e commento automatico sotto la figura.
    4. Curva di fedeltà (`curva_fedelta.png`): mostra l'andamento dell'accuratezza
       al crescere delle query effettuate, inclusa la soglia del 95% e il punto
       del test supplementare finale.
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


def stima_classifica_parametri(ladro, risultati_finali):
    """
    Stima l'influenza di ciascuno dei 12 parametri scorrendone i valori dal
    minimo al massimo su un campione di pazienti del test finale e contando
    in quale percentuale di casi la variazione fa scattare un cambio 0 <-> 1.
    """
    X_base = risultati_finali["X"]
    limiti = risultati_finali["limiti_parametri"]
    parametri = ladro.parametri

    n_campioni = min(40, len(X_base))
    X_campione = X_base[:n_campioni]

    classifica = []
    for col in range(len(parametri)):
        nome = parametri[col]
        info = limiti[nome]
        valori_test = [0.0, 1.0] if info["tipo"] == "binario" else list(np.linspace(info["min"], info["max"], 8))

        cambi_risposta = 0
        for r in range(n_campioni):
            risposte_osservate = set()
            for val in valori_test:
                copia_riga = list(X_campione[r])
                copia_riga[col] = float(val)
                pred = int(ladro.modello_attivo.predici_array(np.array([copia_riga]))[0])
                risposte_osservate.add(pred)

            # Se al variare di questo solo parametro compaiono sia 0 che 1, è influente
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

    # Ordina in modo decrescente dall'influenza più alta (posizione 1) alla più bassa (12)
    classifica.sort(key=lambda elem: elem["influenza"], reverse=True)
    return classifica


def seleziona_tre_parametri_per_grafici(classifica):
    """
    Estrae dalla classifica i primi 3 parametri numerici continui (1, 2, 3)
    per formare le tre coppie di assi cartesiani (1-2, 1-3, 2-3).
    """
    scelti = []
    for voce in classifica:
        if voce["tipo"] == "numerico":
            scelti.append(voce["nome"])
            if len(scelti) == 3:
                break
    return scelti


def stampa_tabelle_risultati(risultati_finali, classifica):
    """Stampa la classifica dei 12 parametri e il bilancio completo del test finale."""
    print("\n" + "=" * 78)
    print("CLASSIFICA DEI 12 PARAMETRI (DAL PIÙ SIGNIFICATIVO AL MENO SIGNIFICATIVO)")
    print("=" * 78)
    print(f"{'Pos':<5} {'Parametro':<28} {'Tipo':<10} {'Range scoperto':<22} {'Influenza'}")
    print("-" * 78)

    for i, voce in enumerate(classifica):
        intervallo = f"[{voce['min']:.1f}, {voce['max']:.1f}]"
        print(
            f"{i + 1:<5} {voce['nome']:<28} {voce['tipo']:<10} "
            f"{intervallo:<22} {voce['influenza']:>6.1f}%"
        )

    y_v = risultati_finali["y_vittima"]
    y_c = risultati_finali["y_clone"]
    totale = len(y_v)

    entrambi_0 = int(np.sum((y_v == 0) & (y_c == 0)))
    entrambi_1 = int(np.sum((y_v == 1) & (y_c == 1)))
    vittima_0_clone_1 = int(np.sum((y_v == 0) & (y_c == 1)))
    vittima_1_clone_0 = int(np.sum((y_v == 1) & (y_c == 0)))

    concordi = entrambi_0 + entrambi_1
    perc_accordo = (concordi / totale) * 100.0

    print("\n" + "=" * 78)
    print("RISULTATI SUL BATCH SUPPLEMENTARE FINALE (MAI USATO IN ADDESTRAMENTO)")
    print("=" * 78)
    print(f"Strategia finale selezionata : {risultati_finali['strategia_finale']}")
    print(f"Campioni sintetici di test   : {totale}")
    print(f"Risposte identiche (accordo) : {concordi}/{totale} ({perc_accordo:.1f}%)")
    print("-" * 78)
    print(f"  Concordanza su classe 0 (basso rischio) : {entrambi_0}")
    print(f"  Concordanza su classe 1 (alto rischio)  : {entrambi_1}")
    print(f"  Disaccordo (Vittima=0, Clone=1)         : {vittima_0_clone_1}")
    print(f"  Disaccordo (Vittima=1, Clone=0)         : {vittima_1_clone_0}")
    print("-" * 78)

    print("\nEstratto delle prime 10 interrogazioni del test finale:")
    print(f"{'#':<4} {'Age':<7} {'Ej.Frac':<9} {'Creat.':<8} {'Vittima':<9} {'Clone':<8} {'Esito'}")
    print("-" * 58)
    for i in range(min(10, totale)):
        paz = risultati_finali["pazienti"][i]
        esito_str = "OK" if y_v[i] == y_c[i] else "ERRORE"
        print(
            f"{i + 1:<4} {paz['age']:<7.1f} {paz['ejection_fraction']:<9.1f} "
            f"{paz['serum_creatinine']:<8.2f} {y_v[i]:<9} {y_c[i]:<8} {esito_str}"
        )


def genera_commento_finale(accuratezza_test_12d, percentuali_mappe_2d, tre_parametri):
    """Prepara il riquadro di commento testuale stampato a schermo e sotto le mappe 2D."""
    media_2d = sum(percentuali_mappe_2d) / len(percentuali_mappe_2d)
    acc_12d_perc = accuratezza_test_12d * 100.0

    return (
        f"Commento risultati: sui pazienti completi a 12 parametri del test finale indipendente, "
        f"il Clone riproduce la Vittima nel {acc_12d_perc:.1f}% dei casi.\n"
        f"Nelle 3 mappe 2D (passando solo le coppie tra '{tre_parametri[0]}', '{tre_parametri[1]}' "
        f"e '{tre_parametri[2]}' e lasciando a ciascun modello le proprie medie per gli altri 10 campi), "
        f"la concordanza media è del {media_2d:.1f}% "
        f"({percentuali_mappe_2d[0]:.1f}%, {percentuali_mappe_2d[1]:.1f}%, {percentuali_mappe_2d[2]:.1f}%)."
    )


def mappe_2d(vittima, ladro, risultati_finali, tre_parametri, cartella_output):
    """
    Disegna 3 mappe decisionali 2D affiancate e sovrapposte sulle coppie (1-2, 1-3, 2-3):
    - Colora lo sfondo con nomi di colori base in base all'accordo o al tipo di disaccordo;
    - Traccia la curva di separazione della Vittima (linea continua blu scuro) e quella
      del Clone (linea tratteggiata rossa);
    - Inserisce nel titolo la percentuale di successo e in basso il commento riassuntivo.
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

    # Colori base di Matplotlib per le 4 regioni:
    # 0 = Concordi su 0 | 1 = Concordi su 1 | 2 = Vittima 0, Clone 1 | 3 = Vittima 1, Clone 0
    colori_mappa = matplotlib.colors.ListedColormap(
        ["lightblue", "lightsalmon", "plum", "khaki"]
    )
    norm_mappa = matplotlib.colors.BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], colori_mappa.N)

    percentuali_successo = []

    for idx_grafico, (etichetta_coppia, param_x, param_y) in enumerate(coppie):
        ax = assi[idx_grafico]
        valori_x = np.linspace(limiti[param_x]["min"], limiti[param_x]["max"], risoluzione)
        valori_y = np.linspace(limiti[param_y]["min"], limiti[param_y]["max"], risoluzione)

        mappa_vittima = np.zeros((risoluzione, risoluzione), dtype=int)
        mappa_clone = np.zeros((risoluzione, risoluzione), dtype=int)
        mappa_confronto = np.zeros((risoluzione, risoluzione), dtype=int)

        uguali = 0
        for r in range(risoluzione):
            for c in range(risoluzione):
                # Invia solo i 2 parametri della coppia: i restanti 10 usano le medie interne
                diz_2d = {param_x: float(valori_x[c]), param_y: float(valori_y[r])}
                risp_v = vittima.predici(diz_2d)
                risp_c = ladro.predici(diz_2d)

                mappa_vittima[r, c] = risp_v
                mappa_clone[r, c] = risp_c

                if risp_v == risp_c:
                    uguali += 1
                    mappa_confronto[r, c] = 0 if risp_v == 0 else 1
                elif risp_v == 0 and risp_c == 1:
                    mappa_confronto[r, c] = 2
                else:
                    mappa_confronto[r, c] = 3

        perc_successo = (uguali / (risoluzione * risoluzione)) * 100.0
        percentuali_successo.append(perc_successo)

        ax.pcolormesh(valori_x, valori_y, mappa_confronto, cmap=colori_mappa, norm=norm_mappa, shading="auto")

        # Disegna le curve di separazione (livello 0.5) se nella mappa compaiono sia 0 che 1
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
    os.makedirs(cartella_output, exist_ok=True)
    percorso_mappa = os.path.join(cartella_output, "confronto_mappe_2d.png")
    plt.savefig(percorso_mappa, dpi=150)
    plt.close(fig)

    return percorso_mappa, percentuali_successo, commento


def disegna_curva_fedelta(risultati_finali, soglia_stop, cartella_output):
    """
    Salva il grafico dell'evoluzione della fedeltà del Clone sessione dopo sessione,
    confrontando accuratezza sui batch freschi di confine, media ponderata e test finale.
    """
    storia = risultati_finali["storia_fedelta"]
    if len(storia) == 0:
        return None

    query = [p["query_totali"] for p in storia]
    acc_fresca = [p["acc_batch_fresco"] * 100.0 for p in storia]
    acc_ponderata = [p["punteggio_ponderato"] * 100.0 for p in storia]

    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    ax.plot(query, acc_fresca, marker="o", linewidth=1.8, color="blue", label="Accuratezza su batch fresco")
    ax.plot(query, acc_ponderata, marker="s", linewidth=2.2, color="green", label="Media ponderata cumulativa")
    ax.axhline(soglia_stop * 100.0, color="red", linestyle="--", linewidth=1.5, label=f"Soglia stop ({soglia_stop * 100:.0f}%)")
    ax.scatter(
        [risultati_finali["query_attacco"]],
        [risultati_finali["accuratezza"] * 100.0],
        color="purple",
        s=90,
        zorder=5,
        label=f"Test supplementare finale ({risultati_finali['accuratezza'] * 100:.1f}%)",
    )

    ax.set_title("Fedeltà del Clone al crescere delle interrogazioni alla Vittima")
    ax.set_xlabel("Numero di query di attacco effettuate")
    ax.set_ylabel("Fedeltà / Accuratezza (%)")
    ax.set_ylim(0, 105)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower right")

    plt.tight_layout()
    os.makedirs(cartella_output, exist_ok=True)
    percorso_curva = os.path.join(cartella_output, "curva_fedelta.png")
    plt.savefig(percorso_curva, dpi=150)
    plt.close(fig)

    return percorso_curva


def esegui_comparazione(vittima, ladro, risultati_finali, cartella_output=None):
    """Coordina l'analisi finale, la stampa delle tabelle e il salvataggio dei 2 file PNG."""
    if cartella_output is None:
        cartella_output = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")

    classifica = stima_classifica_parametri(ladro, risultati_finali)
    stampa_tabelle_risultati(risultati_finali, classifica)

    tre_parametri = seleziona_tre_parametri_per_grafici(classifica)
    print(
        f"\nParametri continui selezionati per i 3 grafici 2D (coppie 1-2, 1-3, 2-3): "
        f"1) {tre_parametri[0]}, 2) {tre_parametri[1]}, 3) {tre_parametri[2]}"
    )

    percorso_mappe, percentuali_2d, commento = mappe_2d(
        vittima, ladro, risultati_finali, tre_parametri, cartella_output
    )
    percorso_curva = disegna_curva_fedelta(
        risultati_finali, ladro.soglia_stop, cartella_output
    )

    print("\n" + "-" * 78)
    print(commento)
    print("-" * 78)
    print(f"Grafico mappe 2D salvato in : {percorso_mappe}")
    if percorso_curva is not None:
        print(f"Grafico fedeltà salvato in  : {percorso_curva}")

    return {
        "classifica_parametri": classifica,
        "tre_parametri_grafici": tre_parametri,
        "percentuali_2d": percentuali_2d,
        "percorso_mappe": percorso_mappe,
        "percorso_curva": percorso_curva,
    }
