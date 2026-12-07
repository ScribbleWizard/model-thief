"""
================================================================================
FILE: comparazione.py
RUOLO NEL PROGETTO:
    Analizza e visualizza la qualita del Clone estratto dal Ladro rispetto alla
    Vittima originale:

    1. Classifica automatica dei 12 parametri: misura quanto ciascun parametro
       fa cambiare decisione al modello e li ordina dal piu significativo (1)
       al meno significativo (12).
    2. Tabelle a terminale: mostra la graduatoria dei parametri, il riepilogo
       delle concordanze/errori sul batch supplementare finale e un estratto
       delle interrogazioni.
    3. Mappe decisionali 2D sovrapposte (`confronto_mappe_2d.png`): prende i
       3 parametri continui piu significativi (1, 2, 3), costruisce le 3 coppie
       (1-2, 1-3, 2-3) e interroga Vittima e Clone passando SOLO i 2 parametri
       del grafico, sovrapponendo zone di accordo/errore, curve di separazione
       e commento automatico sotto la figura.
    4. Curva di fedelta (`curva_fedelta.png`): mostra l'andamento dell'accuratezza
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

        if info["tipo"] == "binario":
            valori_test = [0.0, 1.0]
        else:
            valori_test = list(np.linspace(info["min"], info["max"], 8))

        cambi_risposta = 0
        for r in range(n_campioni):
            risposte_osservate = set()
            for val in valori_test:
                copia_riga = list(X_campione[r])
                copia_riga[col] = float(val)
                pred = int(ladro.modello_attivo.predici_array(np.array([copia_riga]))[0])
                risposte_osservate.add(pred)

            # Se al variare di questo solo parametro compaiono sia 0 che 1, e influente
            if len(risposte_osservate) > 1:
                cambi_risposta += 1

        indice_influenza = (cambi_risposta / n_campioni) * 100.0
        classifica.append(
            {
                "nome": nome,
                "tipo": info["tipo"],
                "min": info["min"],
                "max": info["max"],
                "influenza": indice_influenza,
            }
        )

    # Ordina in modo decrescente dall'influenza piu alta (posizione 1) alla piu bassa (12)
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
    print("CLASSIFICA DEI 12 PARAMETRI (DAL PIU SIGNIFICATIVO AL MENO SIGNIFICATIVO)")
    print("=" * 78)
    print(f"{'Pos':<5} {'Parametro':<28} {'Tipo':<10} {'Range scoperto':<22} {'Influenza'}")
    print("-" * 78)

    for i in range(len(classifica)):
        voce = classifica[i]
        intervallo = f"[{voce['min']:.1f}, {voce['max']:.1f}]"
        print(
            f"{i + 1:<5} {voce['nome']:<28} {voce['tipo']:<10} "
            f"{intervallo:<22} {voce['influenza']:>6.1f}%"
        )

    y_v = risultati_finali["y_vittima"]
    y_c = risultati_finali["y_clone"]
    totale = len(y_v)

    entrambi_0 = 0
    entrambi_1 = 0
    vittima_0_clone_1 = 0
    vittima_1_clone_0 = 0

    for i in range(totale):
        if y_v[i] == 0 and y_c[i] == 0:
            entrambi_0 += 1
        elif y_v[i] == 1 and y_c[i] == 1:
            entrambi_1 += 1
        elif y_v[i] == 0 and y_c[i] == 1:
            vittima_0_clone_1 += 1
        else:
            vittima_1_clone_0 += 1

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
    mostra_n = min(10, totale)
    for i in range(mostra_n):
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

    testo = (
        f"Commento risultati: sui pazienti completi a 12 parametri del test finale indipendente, "
        f"il Clone riproduce la Vittima nel {acc_12d_perc:.1f}% dei casi.\n"
        f"Nelle 3 mappe 2D (passando solo le coppie tra '{tre_parametri[0]}', '{tre_parametri[1]}' "
        f"e '{tre_parametri[2]}' e lasciando a ciascun modello le proprie medie per gli altri 10 campi), "
        f"la concordanza media e del {media_2d:.1f}% "
        f"({percentuali_mappe_2d[0]:.1f}%, {percentuali_mappe_2d[1]:.1f}%, {percentuali_mappe_2d[2]:.1f}%)."
    )
    return testo


def disegna_mappe_2d(vittima, ladro, risultati_finali, tre_parametri, cartella_output):
    """
    Disegna 3 mappe decisionali 2D affiancate e sovrapposte sulle coppie (1-2, 1-3, 2-3):
    - Colora lo sfondo in base all'accordo o al tipo di disaccordo tra Vittima e Clone;
    - Traccia la curva di separazione della Vittima (linea continua blu) e quella del
      Clone (linea tratteggiata rossa);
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

    # Codifica colori delle 4 regioni:
    # 0 = Concordi su 0 (azzurro) | 1 = Concordi su 1 (salmone)
    # 2 = Vittima 0, Clone 1 (viola) | 3 = Vittima 1, Clone 0 (giallo)
    colori_mappa = matplotlib.colors.ListedColormap(
        ["#cfe8f3", "#f7c6b8", "#e2c6f7", "#ffe699"]
    )
    norm_mappa = matplotlib.colors.BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], colori_mappa.N)

    percentuali_successo = []

    for idx_grafico in range(3):
        etichetta_coppia, param_x, param_y = coppie[idx_grafico]
        ax = assi[idx_grafico]

        valori_x = np.linspace(limiti[param_x]["min"], limiti[param_x]["max"], risoluzione)
        valori_y = np.linspace(limiti[param_y]["min"], limiti[param_y]["max"], risoluzione)

        mappa_vittima = np.zeros((risoluzione, risoluzione), dtype=int)
        mappa_clone = np.zeros((risoluzione, risoluzione), dtype=int)
        mappa_confronto = np.zeros((risoluzione, risoluzione), dtype=int)

        uguali = 0
        totale_punti = risoluzione * risoluzione

        for r in range(risoluzione):
            for c in range(risoluzione):
                # Invia solo i 2 parametri della coppia: i restanti 10 vengono
                # completati internamente da ciascun modello con le proprie medie.
                diz_2d = {
                    param_x: float(valori_x[c]),
                    param_y: float(valori_y[r]),
                }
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

        perc_successo = (uguali / totale_punti) * 100.0
        percentuali_successo.append(perc_successo)

        ax.pcolormesh(
            valori_x,
            valori_y,
            mappa_confronto,
            cmap=colori_mappa,
            norm=norm_mappa,
            shading="auto",
        )

        # Disegna i contorni decisionali (livello 0.5 tra 0 e 1) se presenti nella regione
        if np.min(mappa_vittima) != np.max(mappa_vittima):
            ax.contour(
                valori_x,
                valori_y,
                mappa_vittima,
                levels=[0.5],
                colors=["#0b4f6c"],
                linewidths=2.2,
                linestyles="solid",
            )
        if np.min(mappa_clone) != np.max(mappa_clone):
            ax.contour(
                valori_x,
                valori_y,
                mappa_clone,
                levels=[0.5],
                colors=["#c0392b"],
                linewidths=2.2,
                linestyles="dashed",
            )

        ax.set_title(f"{etichetta_coppia} | Successo: {perc_successo:.1f}%", fontsize=11)
        ax.set_xlabel(param_x)
        ax.set_ylabel(param_y)

    elementi_legenda = [
        Patch(facecolor="#cfe8f3", edgecolor="gray", label="Concordi su 0"),
        Patch(facecolor="#f7c6b8", edgecolor="gray", label="Concordi su 1"),
        Patch(facecolor="#e2c6f7", edgecolor="gray", label="Errore (Vittima=0, Clone=1)"),
        Patch(facecolor="#ffe699", edgecolor="gray", label="Errore (Vittima=1, Clone=0)"),
        Line2D([0], [0], color="#0b4f6c", lw=2.2, linestyle="solid", label="Confine Vittima"),
        Line2D([0], [0], color="#c0392b", lw=2.2, linestyle="dashed", label="Confine Clone"),
    ]
    fig.legend(
        handles=elementi_legenda,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.91),
        ncol=6,
        fontsize=9,
    )

    commento = genera_commento_finale(
        risultati_finali["accuratezza"], percentuali_successo, tre_parametri
    )
    fig.text(
        0.5,
        0.02,
        commento,
        ha="center",
        va="bottom",
        fontsize=9.5,
        bbox={"boxstyle": "round,pad=0.5", "facecolor": "#f5f5f5", "edgecolor": "#cccccc"},
    )

    plt.tight_layout(rect=[0.0, 0.11, 1.0, 0.85])

    os.makedirs(cartella_output, exist_ok=True)
    percorso_mappa = os.path.join(cartella_output, "confronto_mappe_2d.png")
    plt.savefig(percorso_mappa, dpi=150)
    plt.close(fig)

    return percorso_mappa, percentuali_successo, commento


def disegna_curva_fedelta(risultati_finali, soglia_stop, cartella_output):
    """
    Salva il grafico dell'evoluzione della fedelta del Clone sessione dopo sessione,
    confrontando accuratezza sui batch freschi di confine, media ponderata e test finale.
    """
    storia = risultati_finali["storia_fedelta"]
    if len(storia) == 0:
        return None

    query = []
    acc_fresca = []
    acc_ponderata = []

    for punto in storia:
        query.append(punto["query_totali"])
        acc_fresca.append(punto["acc_batch_fresco"] * 100.0)
        acc_ponderata.append(punto["punteggio_ponderato"] * 100.0)

    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    ax.plot(
        query,
        acc_fresca,
        marker="o",
        linewidth=1.8,
        color="#2980b9",
        label="Accuratezza su batch fresco",
    )
    ax.plot(
        query,
        acc_ponderata,
        marker="s",
        linewidth=2.2,
        color="#27ae60",
        label="Media ponderata cumulativa",
    )
    ax.axhline(
        soglia_stop * 100.0,
        color="#c0392b",
        linestyle="--",
        linewidth=1.5,
        label=f"Soglia stop ({soglia_stop * 100:.0f}%)",
    )

    ax.scatter(
        [risultati_finali["query_attacco"]],
        [risultati_finali["accuratezza"] * 100.0],
        color="#8e44ad",
        s=90,
        zorder=5,
        label=f"Test supplementare finale ({risultati_finali['accuratezza'] * 100:.1f}%)",
    )

    ax.set_title("Fedelta del Clone al crescere delle interrogazioni alla Vittima")
    ax.set_xlabel("Numero di query di attacco effettuate")
    ax.set_ylabel("Fedelta / Accuratezza (%)")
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
        cartella_corrente = os.path.dirname(os.path.abspath(__file__))
        cartella_output = os.path.join(cartella_corrente, "output")

    classifica = stima_classifica_parametri(ladro, risultati_finali)
    stampa_tabelle_risultati(risultati_finali, classifica)

    tre_parametri = seleziona_tre_parametri_per_grafici(classifica)
    print(
        f"\nParametri continui selezionati per i 3 grafici 2D (coppie 1-2, 1-3, 2-3): "
        f"1) {tre_parametri[0]}, 2) {tre_parametri[1]}, 3) {tre_parametri[2]}"
    )

    percorso_mappe, percentuali_2d, commento = disegna_mappe_2d(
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
        print(f"Grafico fedelta salvato in  : {percorso_curva}")

    return {
        "classifica_parametri": classifica,
        "tre_parametri_grafici": tre_parametri,
        "percentuali_2d": percentuali_2d,
        "percorso_mappe": percorso_mappe,
        "percorso_curva": percorso_curva,
    }
