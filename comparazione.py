"""
================================================================================
FILE: comparazione.py
RUOLO NEL PROGETTO:
    Analizza e visualizza la qualità del Clone estratto dal Ladro rispetto alla
    Vittima originale, salvando tutto in modo ordinato nella cartella `output/`:

    1. Classifica automatica dei 12 parametri (dal più significativo 1 al 12);
    2. Mappe decisionali 2D sovrapposte (`mappe_2d` -> `confronto_mappe_2d.png`);
    3. Curva di fedeltà (`disegna_curva_fedelta` -> `curva_fedelta.png`);
    4. Report completo in Markdown (`salva_report_markdown` -> `report_simulazione.md`)
       con tabelle, struttura del consiglio, commento e grafici incorporati.
================================================================================
"""

from datetime import datetime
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

    classifica.sort(key=lambda elem: elem["influenza"], reverse=True)
    return classifica


def seleziona_tre_parametri_per_grafici(classifica):
    """Estrae i primi 3 parametri numerici continui (1, 2, 3) per le coppie 1-2, 1-3, 2-3."""
    scelti = []
    for voce in classifica:
        if voce["tipo"] == "numerico":
            scelti.append(voce["nome"])
            if len(scelti) == 3:
                break
    return scelti


def genera_commento_finale(accuratezza_test_12d, percentuali_mappe_2d, tre_parametri):
    """Prepara il commento testuale inserito sotto le mappe 2D e nel report Markdown."""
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
    """Salva il grafico della fedeltà del Clone al crescere delle query effettuate."""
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


def __formatta_membri_markdown(modello):
    """Restituisce le righe Markdown con i dettagli dei membri di un modello o comitato."""
    righe = []
    for idx, clone in enumerate(modello.cloni):
        info = getattr(clone, "info_addestramento", {})
        elenco_b = ", ".join(info.get("batch", []))
        righe.append(
            f"- **Membro {idx + 1}**: dati totali `{info.get('n_totale', '?')}` "
            f"(train `{info.get('n_train', '?')}`, test `{info.get('n_test', '?')}`) · "
            f"accuratezza interna `{info.get('acc_test', 0.0) * 100:.1f}%` "
            f"(caso `{info.get('prob_caso', 0.0) * 100:.1f}%`) · "
            f"peso voto `{modello.pesi[idx] * 100:.1f}%` · batch `[{elenco_b}]`"
        )
    return righe


def salva_report_markdown(ladro, risultati_finali, classifica, tre_parametri, commento, cartella_output):
    """
    Scrive l'intero riepilogo finale (sessioni, struttura del consiglio, classifica
    dei 12 parametri, test indipendente e grafici) in `output/report_simulazione.md`.
    """
    tot_0 = sum(int(np.sum(t["y"] == 0)) for t in ladro.tabelle_vittima)
    tot_1 = sum(int(np.sum(t["y"] == 1)) for t in ladro.tabelle_vittima)

    y_v = risultati_finali["y_vittima"]
    y_c = risultati_finali["y_clone"]
    totale = len(y_v)
    entrambi_0 = int(np.sum((y_v == 0) & (y_c == 0)))
    entrambi_1 = int(np.sum((y_v == 1) & (y_c == 1)))
    vittima_0_clone_1 = int(np.sum((y_v == 0) & (y_c == 1)))
    vittima_1_clone_0 = int(np.sum((y_v == 1) & (y_c == 0)))
    concordi = entrambi_0 + entrambi_1

    data_ora = datetime.now().strftime("%d/%m/%Y %H:%M:%S")
    righe = [
        "# Report Simulazione — Ladro di Modelli",
        "",
        f"- **Data e ora**: {data_ora}",
        f"- **Seme casuale utilizzato**: `{risultati_finali.get('seme', ladro.seme)}`",
        f"- **Query di sondaggio limiti**: `{ladro.query_sondaggio}`",
        f"- **Query di attacco**: `{ladro.query_attacco}` (classe `0`: `{tot_0}`, classe `1`: `{tot_1}`)",
        f"- **Batch promossi dal filtro**: `{len(ladro.batch_validi)}` su `{len(ladro.tabelle_vittima) - 1}` valutati",
        f"- **Versioni salvate (stile Git)**: `{len(ladro.cronologia_versioni)}`",
        "",
        "---",
        "",
        "## 1. Riepilogo delle Sessioni di Attacco",
        "",
        "| Sessione | Query totali | Batch fresco | Media ponderata | Strategia vincitrice |",
        "| :---: | :---: | :---: | :---: | :--- |",
    ]

    for s in ladro.storia_fedelta:
        righe.append(
            f"| {s['sessione']} | {s['query_totali']} | {s['acc_batch_fresco'] * 100:.1f}% | "
            f"{s['punteggio_ponderato'] * 100:.1f}% | `{s['strategia']}` |"
        )

    righe.extend(["", "## 2. Struttura del Modello Vincitore e del Consiglio (Comitato)", ""])
    attivo = ladro.modello_attivo
    if attivo is not None:
        righe.append(f"**Modello finale attivo**: `{attivo.strategia}` (membri: `{len(attivo.cloni)}`)")
        righe.extend(__formatta_membri_markdown(attivo))

    comitato = ladro.ultimo_comitato_gara
    if comitato is not None and comitato is not attivo:
        righe.extend(["", f"**Ultimo Consiglio/Comitato formato in gara**: `{comitato.strategia}` (membri: `{len(comitato.cloni)}`)"])
        righe.extend(__formatta_membri_markdown(comitato))

    righe.extend(
        [
            "",
            "---",
            "",
            "## 3. Classifica dei 12 Parametri (dal più significativo al meno significativo)",
            "",
            "| Pos | Parametro | Tipo | Range scoperto | Influenza |",
            "| :---: | :--- | :---: | :---: | :---: |",
        ]
    )
    for i, voce in enumerate(classifica):
        righe.append(
            f"| {i + 1} | `{voce['nome']}` | {voce['tipo']} | "
            f"`[{voce['min']:.1f}, {voce['max']:.1f}]` | {voce['influenza']:.1f}% |"
        )

    righe.extend(
        [
            "",
            f"**Parametri continui selezionati per le 3 mappe 2D**: "
            f"1) `{tre_parametri[0]}`, 2) `{tre_parametri[1]}`, 3) `{tre_parametri[2]}`",
            "",
            "---",
            "",
            "## 4. Risultati sul Batch Supplementare Finale (mai usato in addestramento)",
            "",
            f"- **Strategia finale selezionata**: `{risultati_finali['strategia_finale']}`",
            f"- **Accordo complessivo**: **`{concordi}/{totale}` ({(concordi / totale) * 100:.1f}%)**",
            f"- Concordanza su classe `0` (basso rischio): `{entrambi_0}`",
            f"- Concordanza su classe `1` (alto rischio): `{entrambi_1}`",
            f"- Disaccordo (`Vittima=0, Clone=1`): `{vittima_0_clone_1}`",
            f"- Disaccordo (`Vittima=1, Clone=0`): `{vittima_1_clone_0}`",
            "",
            "### Estratto delle prime 10 interrogazioni del test finale",
            "",
            "| # | Age | Ej. Frac. | Serum Creat. | Vittima | Clone | Esito |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )

    for i in range(min(10, totale)):
        paz = risultati_finali["pazienti"][i]
        esito_str = "OK" if y_v[i] == y_c[i] else "ERRORE"
        righe.append(
            f"| {i + 1} | {paz['age']:.1f} | {paz['ejection_fraction']:.1f} | "
            f"{paz['serum_creatinine']:.2f} | {y_v[i]} | {y_c[i]} | {esito_str} |"
        )

    righe.extend(
        [
            "",
            "---",
            "",
            "## 5. Commento e Grafici Generati",
            "",
            f"> {commento.replace(chr(10), chr(10) + '> ')}",
            "",
            "### Mappe Decisionali 2D (Coppie 1-2, 1-3, 2-3)",
            "![Confronto Mappe 2D](confronto_mappe_2d.png)",
            "",
            "### Curva di Fedeltà del Clone",
            "![Curva di Fedeltà](curva_fedelta.png)",
            "",
        ]
    )

    os.makedirs(cartella_output, exist_ok=True)
    percorso_report = os.path.join(cartella_output, "report_simulazione.md")
    with open(percorso_report, "w", encoding="utf-8") as file_md:
        file_md.write("\n".join(righe))

    return percorso_report


def esegui_comparazione(vittima, ladro, risultati_finali, cartella_output=None):
    """Coordina l'analisi finale, salva i 2 grafici PNG e scrive `report_simulazione.md`."""
    if cartella_output is None:
        cartella_output = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")

    classifica = stima_classifica_parametri(ladro, risultati_finali)
    tre_parametri = seleziona_tre_parametri_per_grafici(classifica)

    percorso_mappe, percentuali_2d, commento = mappe_2d(
        vittima, ladro, risultati_finali, tre_parametri, cartella_output
    )
    percorso_curva = disegna_curva_fedelta(
        risultati_finali, ladro.soglia_stop, cartella_output
    )
    percorso_report = salva_report_markdown(
        ladro, risultati_finali, classifica, tre_parametri, commento, cartella_output
    )

    return {
        "classifica_parametri": classifica,
        "tre_parametri_grafici": tre_parametri,
        "percentuali_2d": percentuali_2d,
        "percorso_mappe": percorso_mappe,
        "percorso_curva": percorso_curva,
        "percorso_report": percorso_report,
    }
