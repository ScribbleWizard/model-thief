"""
================================================================================
FILE: main.py
RUOLO NEL PROGETTO:
    Coordinatore principale del progetto `model-thief`:
    1. Istanzia la `Vittima` sul dataset locale Heart Failure;
    2. Avvia l'attacco di `LadroDiModelli` (con seme casuale basato sul tempo
       per ottenere run sempre diverse);
    3. Esegue il test supplementare finale e salva tabelle, commenti e grafici
       nella cartella `output/` (`report_simulazione.md` + 2 immagini PNG).
================================================================================
"""

from comparazione import esegui_comparazione
from ladro import LadroDiModelli
from vittima import PERCORSO_DATASET_DEFAULT, Vittima


def avvia_progetto():
    """Sequenza principale: Vittima -> Ladro -> Test Finale -> Report Markdown + Grafici."""
    print("Avvio simulazione Model Extraction Attack (Heart Failure)...")
    vittima = Vittima(PERCORSO_DATASET_DEFAULT)

    # seme=None genera un seme diverso dal tempo di sistema a ogni esecuzione
    ladro = LadroDiModelli(vittima, seme=None)
    print(f"Seme casuale di questa run: {ladro.seme}")

    ladro.esegui_attacco(stampa=False)
    risultati_finali = ladro.esegui_test_finale(numero_campioni=120)
    output_creati = esegui_comparazione(vittima, ladro, risultati_finali)

    print(
        f"Simulazione completata! Fedeltà test finale: {risultati_finali['accuratezza'] * 100:.1f}% "
        f"(strategia: {risultati_finali['strategia_finale']})."
    )
    print(f"Report completo salvato in : {output_creati['percorso_report']}")
    print(f"Mappe 2D salvate in        : {output_creati['percorso_mappe']}")
    print(f"Curva fedeltà salvata in   : {output_creati['percorso_curva']}")


if __name__ == "__main__":
    avvia_progetto()
