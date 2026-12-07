"""
================================================================================
FILE: main.py
RUOLO NEL PROGETTO:
    Punto di ingresso unico (Coordinatore) dell'intero progetto `model-thief`:

    1. Controlla prima degli import scientifici che `numpy`, `matplotlib` e
       `scikit-learn` siano installate nell'ambiente virtuale attivo, mostrando
       altrimenti la guida passo-passo per configurare `.venv` e `pip`.
    2. Controlla che il dataset `heart_failure_clinical_records_dataset.csv`
       sia presente nella cartella e, se mancante, lo scarica automaticamente
       dall'archivio pubblico UCI Machine Learning Repository.
    3. Istanzia la `Vittima`, avvia l'attacco di `LadroDiModelli`, stampa il
       riepilogo tabellato delle sessioni e la radiografia dei membri del
       consiglio/modello finale.
    4. Esegue il test supplementare finale e lancia `comparazione.py` per
       produrre le tabelle dei parametri e i grafici in `output/`.
================================================================================
"""

import io
import os
import sys
import urllib.request
import zipfile


def verifica_librerie():
    """
    Controlla con `try / except` la disponibilita delle librerie esterne prima
    di importare gli altri moduli del progetto, evitando errori criptici.
    """
    mancanti = []
    for pacchetto, nome_pip in [
        ("numpy", "numpy"),
        ("matplotlib", "matplotlib"),
        ("sklearn", "scikit-learn"),
    ]:
        try:
            __import__(pacchetto)
        except ImportError:
            mancanti.append(nome_pip)

    if len(mancanti) > 0:
        print("=" * 72)
        print("ATTENZIONE: mancano alcune librerie necessarie per avviare il progetto:")
        print("  -> " + ", ".join(mancanti))
        print("\nPer creare l'ambiente virtuale e installarle, esegui da terminale:")
        print("  1) python -m venv .venv")
        if os.name == "nt":
            print("  2) .venv\\Scripts\\activate")
        else:
            print("  2) source .venv/bin/activate")
        print("  3) python -m pip install -r requirements.txt")
        print("=" * 72)
        sys.exit(1)


def assicura_dataset(percorso_csv):
    """
    Se il dataset CSV e gia nella cartella lo usa direttamente; altrimenti
    scarica l'archivio ZIP ufficiale da UCI ed estrae il file `.csv`.
    """
    if os.path.exists(percorso_csv):
        print(f"[Setup] Dataset trovato localmente: {os.path.basename(percorso_csv)}")
        return

    url_uci = "https://archive.ics.uci.edu/static/public/519/heart+failure+clinical_records.zip"
    # URL ufficiale statico UCI (ID 519)
    url_uci = "https://archive.ics.uci.edu/static/public/519/heart+failure+clinical+records.zip"
    print("[Setup] Dataset locale non trovato. Avvio download da UCI Repository...")

    try:
        richiesta = urllib.request.Request(url_uci, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(richiesta, timeout=20) as risposta:
            contenuto_zip = risposta.read()

        with zipfile.ZipFile(io.BytesIO(contenuto_zip)) as archivio:
            for nome_interno in archivio.namelist():
                if nome_interno.endswith(".csv"):
                    with open(percorso_csv, "wb") as file_dest:
                        file_dest.write(archivio.read(nome_interno))
                    print(f"[Setup] Dataset scaricato e salvato in: {percorso_csv}")
                    return

        raise FileNotFoundError("Nessun file .csv trovato nell'archivio scaricato.")
    except Exception as errore:
        print(f"[Errore] Impossibile scaricare automaticamente il dataset: {errore}")
        print("Copia manualmente 'heart_failure_clinical_records_dataset.csv' in model-thief.")
        sys.exit(1)


def stampa_tabella_sessioni(ladro):
    """
    Stampa a schermo la tabella cronologica delle sessioni dell'attacco
    e la composizione interna del Modello Vincitore e dell'ultimo Consiglio.
    """
    print("\n" + "=" * 78)
    print("RIEPILOGO TABELLATO DELLE SESSIONI DI ATTACCO")
    print("=" * 78)
    print(f"{'Sess.':<7} {'Query tot.':<12} {'Batch fresco':<15} {'Media pond.':<14} {'Strategia vincitrice'}")
    print("-" * 78)

    for riga in ladro.storia_fedelta:
        print(
            f"{riga['sessione']:<7} "
            f"{riga['query_totali']:<12} "
            f"{riga['acc_batch_fresco'] * 100:>10.1f}%    "
            f"{riga['punteggio_ponderato'] * 100:>10.1f}%   "
            f"{riga['strategia']}"
        )

    tot_0 = 0
    tot_1 = 0
    for tab in ladro.tabelle_vittima:
        for val in tab["y"]:
            if int(val) == 0:
                tot_0 += 1
            else:
                tot_1 += 1

    print("-" * 78)
    print(
        f"Totale query sondaggio limiti : {ladro.query_sondaggio}\n"
        f"Totale query di attacco       : {ladro.query_attacco} (classe 0: {tot_0}, classe 1: {tot_1})\n"
        f"Batch superati al filtro      : {len(ladro.batch_validi)} su {len(ladro.tabelle_vittima) - 1} valutati\n"
        f"Versioni salvate (stile Git)  : {len(ladro.cronologia_versioni)}"
    )

    print("\n" + "=" * 78)
    print("STRUTTURA FINALE DEL MODELLO VINCITORE E DEL CONSIGLIO (COMITATO)")
    print("=" * 78)
    attivo = ladro.modello_attivo
    if attivo is not None:
        print(f"Modello finale attivo : {attivo.strategia} (membri: {len(attivo.cloni)})")
        for idx, clone in enumerate(attivo.cloni):
            info = getattr(clone, "info_addestramento", {})
            elenco_b = ", ".join(info.get("batch", []))
            print(
                f"  - Membro {idx + 1}: dati totali={info.get('n_totale', '?')} "
                f"(train={info.get('n_train', '?')}, test={info.get('n_test', '?')}) | "
                f"acc. interna={info.get('acc_test', 0.0) * 100:.1f}% "
                f"(caso={info.get('prob_caso', 0.0) * 100:.1f}%) | peso voto={attivo.pesi[idx] * 100:.1f}% | "
                f"batch=[{elenco_b}]"
            )

    comitato = ladro.ultimo_comitato_gara
    if comitato is not None and comitato is not attivo:
        print(
            f"\nUltimo Consiglio/Comitato formato in gara : "
            f"{comitato.strategia} (membri: {len(comitato.cloni)})"
        )
        for idx, clone in enumerate(comitato.cloni):
            info = getattr(clone, "info_addestramento", {})
            elenco_b = ", ".join(info.get("batch", []))
            print(
                f"  - Membro {idx + 1}: dati totali={info.get('n_totale', '?')} "
                f"(train={info.get('n_train', '?')}, test={info.get('n_test', '?')}) | "
                f"acc. interna={info.get('acc_test', 0.0) * 100:.1f}% "
                f"(caso={info.get('prob_caso', 0.0) * 100:.1f}%) | peso voto={comitato.pesi[idx] * 100:.1f}% | "
                f"batch=[{elenco_b}]"
            )


def avvia_progetto():
    """Sequenza principale: verifica ambiente -> Vittima -> Ladro -> Comparazione."""
    verifica_librerie()

    from comparazione import esegui_comparazione
    from ladro import LadroDiModelli
    from vittima import PERCORSO_DATASET_DEFAULT, Vittima

    print("=" * 78)
    print("SIMULAZIONE MODEL EXTRACTION ATTACK - SCENARIO BIOTECH (HEART FAILURE)")
    print("=" * 78)
    print("1) Inizializzazione della Vittima (SVM con dataset, medie e pesi segreti)...")
    assicura_dataset(PERCORSO_DATASET_DEFAULT)
    vittima = Vittima(PERCORSO_DATASET_DEFAULT)
    print("   -> Vittima pronta. Esposto all'esterno il solo metodo .predici(dizionario).\n")

    print("2) Avvio del Ladro di Modelli (sondaggio limiti, batch adattivi, comitati di Reti Neurali)...")
    ladro = LadroDiModelli(vittima)
    ladro.esegui_attacco(verboso=True)
    stampa_tabella_sessioni(ladro)

    print("\n3) Generazione del batch supplementare finale e comparazione grafica/tabellare...")
    risultati_finali = ladro.esegui_test_finale(numero_campioni=120)
    esegui_comparazione(vittima, ladro, risultati_finali)

    print("\nSimulazione completata con successo.")


if __name__ == "__main__":
    avvia_progetto()
