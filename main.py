"""
================================================================================
FILE: main.py
RUOLO NEL PROGETTO:
    Coordinatore principale del progetto `model-thief`:
    1. Istanzia la `Vittima` sul dataset locale Heart Failure;
    2. Avvia l'attacco di `LadroDiModelli` (con seme casuale basato sul tempo
       per ottenere run sempre diverse);
    3. Esegue il test supplementare finale, stampa il riepilogo in console e salva
       i 2 grafici PNG in una nuova sottocartella `output/run_N/`.
================================================================================
"""

from comparazione import esegui_comparazione
from ladro import LadroDiModelli
from vittima import Vittima


def avvia_progetto():
    """Sequenza principale: Vittima -> Ladro -> Test Finale -> Stampa Console + Grafici."""
    print("Avvio simulazione Model Extraction Attack (Heart Failure)...")
    vittima = Vittima()

    # Senza seme fisso, LadroDiModelli ne genera uno nuovo dal tempo di sistema
    ladro = LadroDiModelli(vittima)
    print(f"Seme casuale di questa run: {ladro.seme}")

    ladro.esegui_attacco(stampa=False)
    risultati_finali = ladro.esegui_test_finale()
    output_creati = esegui_comparazione(vittima, ladro, risultati_finali)

    print(
        f"Simulazione completata! Fedeltà test finale: {risultati_finali['accuratezza'] * 100:.1f}% "
        f"(strategia: {risultati_finali['strategia_finale']})."
    )
    print(f"Mappe 2D salvate in      : {output_creati['percorso_mappe']}")
    print(f"Curva fedeltà salvata in : {output_creati['percorso_curva']}")


if __name__ == "__main__":
    avvia_progetto()
