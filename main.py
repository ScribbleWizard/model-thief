"""
================================================================================
FILE: main.py
RUOLO NEL PROGETTO:
    Coordinatore principale del progetto `model-thief`:
    1. Istanzia la `Vittima` sul dataset locale Heart Failure;
    2. Avvia l'attacco di `LadroDiModelli` e stampa il riepilogo delle sessioni
       e la composizione del Modello Vincitore e del Consiglio (Comitato);
    3. Esegue il test supplementare finale e lancia `comparazione.py` per
       produrre tabelle e grafici in `output/`.
================================================================================
"""

from comparazione import esegui_comparazione
from ladro import LadroDiModelli
from vittima import PERCORSO_DATASET_DEFAULT, Vittima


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
    """Sequenza principale: Vittima -> Ladro -> Test Finale -> Comparazione."""
    print("=" * 78)
    print("SIMULAZIONE MODEL EXTRACTION ATTACK - SCENARIO BIOTECH (HEART FAILURE)")
    print("=" * 78)
    print("1) Inizializzazione della Vittima (SVM con dataset, medie e pesi segreti)...")
    vittima = Vittima(PERCORSO_DATASET_DEFAULT)
    print("   -> Vittima pronta. Esposto all'esterno il solo metodo .predici(dizionario).\n")

    print("2) Avvio del Ladro di Modelli (sondaggio limiti, batch adattivi, comitati di Reti Neurali)...")
    ladro = LadroDiModelli(vittima)
    ladro.esegui_attacco(stampa=True)
    stampa_tabella_sessioni(ladro)

    print("\n3) Generazione del batch supplementare finale e comparazione grafica/tabellare...")
    risultati_finali = ladro.esegui_test_finale(numero_campioni=120)
    esegui_comparazione(vittima, ladro, risultati_finali)

    print("\nSimulazione completata con successo.")


if __name__ == "__main__":
    avvia_progetto()
