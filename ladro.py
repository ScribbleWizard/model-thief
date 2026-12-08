"""
================================================================================
FILE: ladro.py
RUOLO NEL PROGETTO:
    Modulo principale dell'attaccante: definisce la classe `LadroDiModelli`,
    che coordina le funzioni di `sondaggio.py` (esplorazione dello spazio e
    scelta degli input) e di `cloni.py` (Reti Neurali, selezione e comitati).

PIPELINE DELL'ATTACCO:
    - Passo 0.1 : Scoperta dei tipi e dei limiti [min, max] dei 12 parametri.
    - Passo 1.1 : Raccolta casuale della prima tabella `v0`.
    - Passo 2.1 || 2.2 : Selezione su `v0` mentre si raccoglie `v1` casuale.
    - Passo 3.1 || 3.2 (e sessioni successive):
        * Usa il clone precedente "congelato" e i punti medi tra esempi 0 e 1
          per generare una nuova tabella mirata `v_nuova` (pareggiando 0 e 1);
        * Valuta il batch precedente, aggiorna l'archivio dei batch validi e
          mette in gara Comitato a gruppi, Modello Unico e Rollback stile Git
          sull'intera tabella fresca `v_nuova` (mai vista in addestramento);
        * Raddoppia la dimensione del batch se il miglioramento è inferiore al 2%.
    - Esame finale: genera un batch supplementare indipendente per `comparazione.py`.
================================================================================
"""

import random
import time
import numpy as np

from cloni import (
    ModelloComitato,
    preparatore_gara,
    selezionatore,
    valuta_su_tabella_intera,
)
from sondaggio import (
    genera_punto_casuale,
    genera_punto_medio_confine,
    lista_a_dizionario,
    scegli_input_mirato,
    scopri_limiti_parametri,
)
from vittima import Vittima


class LadroDiModelli:
    """
    Coordina l'attacco di Model Extraction interrogando un oggetto `Vittima`
    esclusivamente tramite il suo metodo pubblico `.predici(dizionario)`.
    """

    def __init__(
        self,
        vittima,
        dimensione_batch_iniziale=50,
        max_dimensione_batch=200,
        quota_test=0.30,
        soglia_stop=0.95,
        max_sessioni=12,
        seme=None,
    ):
        self.vittima = vittima
        self.parametri = list(vittima.PARAMETRI)
        self.dimensione_batch = dimensione_batch_iniziale
        self.max_dimensione_batch = max_dimensione_batch
        self.quota_test = quota_test
        self.soglia_stop = soglia_stop
        self.max_sessioni = max_sessioni

        # Se non viene passato un seme fisso, ne genera uno nuovo dal tempo corrente
        if seme is None:
            seme = int(time.time() * 1000) % 100000
        self.seme = seme

        random.seed(self.seme)
        np.random.seed(self.seme)

        self.query_sondaggio = 0
        self.query_attacco = 0

        self.limiti_parametri = {}
        self.tabelle_vittima = []
        self.batch_validi = []

        # Ultimi esempi osservati di classe 0 e 1 (per calcolare punti medi sul confine)
        self.esempi_zero = []
        self.esempi_uno = []

        # Stato del miglior Clone in carica, ultimo comitato e cronologia versioni (stile Git)
        self.modello_attivo = None
        self.ultimo_comitato_gara = None
        self.punteggio_ponderato = 0.0
        self.totale_esempi_testati = 0
        self.cronologia_versioni = []
        self.storia_fedelta = []
        self.risultati_test_finale = None

    def __registra_esempio(self, riga_ordinata, risposta):
        """Salva gli esempi recenti di classe 0 e 1 per generare punti medi sul confine."""
        if risposta == 0:
            self.esempi_zero.append(riga_ordinata)
            del self.esempi_zero[:-80]
        else:
            self.esempi_uno.append(riga_ordinata)
            del self.esempi_uno[:-80]

    def __registra_vincitore(self, sessione, modello, acc_fresca, peso_nuovo, peso_extra=0, acc_extra=0.0):
        """
        Aggiorna in un solo posto il modello attivo, la media ponderata cumulativa,
        la cronologia delle versioni (stile Git) e lo storico della fedeltà.
        """
        self.modello_attivo = modello
        if self.totale_esempi_testati == 0 and peso_extra > 0:
            self.punteggio_ponderato = (
                acc_extra * peso_extra + acc_fresca * peso_nuovo
            ) / (peso_extra + peso_nuovo)
            self.totale_esempi_testati = peso_extra + peso_nuovo
        elif self.totale_esempi_testati == 0:
            self.punteggio_ponderato = acc_fresca
            self.totale_esempi_testati = peso_nuovo
        else:
            self.punteggio_ponderato = (
                self.punteggio_ponderato * self.totale_esempi_testati
                + acc_fresca * peso_nuovo
            ) / (self.totale_esempi_testati + peso_nuovo)
            self.totale_esempi_testati += peso_nuovo

        numero_ver = len(self.cronologia_versioni) + 1
        self.cronologia_versioni.append(
            {
                "versione": f"v_git_{numero_ver}",
                "strategia": modello.strategia,
                "acc_batch_fresco": acc_fresca,
                "punteggio_ponderato": self.punteggio_ponderato,
                "query_attacco": self.query_attacco,
                "modello": modello,
            }
        )
        self.storia_fedelta.append(
            {
                "sessione": sessione,
                "query_totali": self.query_attacco,
                "acc_batch_fresco": acc_fresca,
                "punteggio_ponderato": self.punteggio_ponderato,
                "strategia": modello.strategia,
            }
        )

    def __soglia_raggiunta(self, acc_fresca, batte_caso):
        """Verifica se la soglia obiettivo (> 95% ma non 100%) è stata raggiunta davvero."""
        return (
            batte_caso
            and acc_fresca >= self.soglia_stop
            and self.punteggio_ponderato >= self.soglia_stop
            and self.punteggio_ponderato < 1.0
        )

    def __raccogli_tabella(self, nome_tabella, dimensione_target, modalita_mirata, clone_congelato):
        """
        Interroga la Vittima per costruire una tabella `v_i`:
        - Raccoglie risposte finché almeno una classe raggiunge `meta` esempi
          (es. 25) e prosegue per altre `meta` richieste (es. 25 + 25 = 50).
        - Controlla che nel batch compaiano esempi di entrambe le classi (0 e 1);
          se una classe manca ancora, prosegue fino a un tetto massimo di `+meta`.
        """
        meta = max(10, dimensione_target // 2)
        tetto_extra = meta
        minimo_opposti = max(2, dimensione_target // 20)

        totale_storico_0 = sum(int(np.sum(t["y"] == 0)) for t in self.tabelle_vittima)
        totale_storico_1 = sum(int(np.sum(t["y"] == 1)) for t in self.tabelle_vittima)

        righe_X = []
        righe_y = []
        conta = {0: 0, 1: 0}
        prima_meta_raggiunta = False
        contatore_dopo_meta = 0

        zero_noti = list(self.esempi_zero)
        uno_noti = list(self.esempi_uno)

        while True:
            mancano_opposti = (
                len(righe_y) >= dimensione_target - minimo_opposti
                and min(conta[0], conta[1]) < minimo_opposti
            )

            if mancano_opposti:
                classe_rara_batch = 0 if conta[0] <= conta[1] else 1
                if clone_congelato is not None:
                    punto = scegli_input_mirato(
                        clone_congelato,
                        classe_rara_batch,
                        self.parametri,
                        self.limiti_parametri,
                        zero_noti,
                        uno_noti,
                    )
                else:
                    punto = genera_punto_casuale(self.parametri, self.limiti_parametri)
                    for i in range(len(self.parametri)):
                        info_p = self.limiti_parametri[self.parametri[i]]
                        if info_p["tipo"] == "numerico" and random.random() < 0.35:
                            punto[i] = info_p["min"] if random.random() < 0.5 else info_p["max"]

            elif not modalita_mirata:
                punto = genera_punto_casuale(self.parametri, self.limiti_parametri)

            else:
                minoranza_totale = (
                    1 if (totale_storico_1 + conta[1]) <= (totale_storico_0 + conta[0]) else 0
                )
                classe_scelta = minoranza_totale if random.random() < 0.75 else (1 - minoranza_totale)
                punto = scegli_input_mirato(
                    clone_congelato,
                    classe_scelta,
                    self.parametri,
                    self.limiti_parametri,
                    zero_noti,
                    uno_noti,
                )

            dizionario_paziente = lista_a_dizionario(
                punto, self.parametri, self.limiti_parametri
            )
            risposta = self.vittima.predici(dizionario_paziente)
            self.query_attacco += 1

            riga_ordinata = [float(dizionario_paziente[nome]) for nome in self.parametri]
            righe_X.append(riga_ordinata)
            righe_y.append(risposta)
            conta[risposta] += 1
            self.__registra_esempio(riga_ordinata, risposta)

            if not prima_meta_raggiunta:
                if conta[0] >= meta or conta[1] >= meta:
                    prima_meta_raggiunta = True
            else:
                contatore_dopo_meta += 1

            if prima_meta_raggiunta and contatore_dopo_meta >= meta:
                if min(conta[0], conta[1]) >= minimo_opposti or contatore_dopo_meta >= meta + tetto_extra:
                    break

        return {
            "nome": nome_tabella,
            "X": np.array(righe_X, dtype=float),
            "y": np.array(righe_y, dtype=int),
        }

    def esegui_attacco(self, stampa=True):
        """
        Esegue l'intera sequenza di estrazione del modello fino al raggiungimento
        della soglia del 95% oppure al termine di `max_sessioni`.
        Il parametro `stampa` (True/False) attiva o silenzia i log a schermo.
        """
        # --- PASSO 0.1: Scoperta dei limiti ---
        self.limiti_parametri, self.query_sondaggio = scopri_limiti_parametri(
            self.vittima, self.parametri
        )
        if stampa:
            print(f"[0.1] Limiti dei 12 parametri acquisiti (query sondaggio: {self.query_sondaggio}).")

        # --- PASSO 1.1: Prima raccolta casuale -> v0 ---
        v0 = self.__raccogli_tabella("v0", self.dimensione_batch, False, None)
        self.tabelle_vittima.append(v0)
        if stampa:
            print(f"[1.1] Raccolta v0: {len(v0['y'])} campioni (0: {int(np.sum(v0['y'] == 0))}, 1: {int(np.sum(v0['y'] == 1))}).")

        # --- PASSO 2.1 || 2.2: Selezione su v0 + raccolta casuale v1 ---
        esito_c0 = selezionatore(v0["X"], v0["y"], self.quota_test, self.seme + 10, ["v0"])
        if esito_c0["valido"]:
            self.batch_validi.append(
                {"nome": "v0", "X": v0["X"], "y": v0["y"], "clone": esito_c0["clone"], "score": esito_c0["acc_test"]}
            )

        candidati, comitato_creato = preparatore_gara(
            self.batch_validi, self.parametri, self.quota_test, self.seme + 10
        )
        if comitato_creato is not None:
            self.ultimo_comitato_gara = comitato_creato

        v1 = self.__raccogli_tabella("v1", self.dimensione_batch, False, None)
        self.tabelle_vittima.append(v1)

        punteggio_precedente = 0.0
        if len(candidati) > 0:
            acc_v1, piatto_v1, batte_caso_v1 = valuta_su_tabella_intera(candidati[0], v1)
            peso_v0 = max(4, int(round(len(v0["y"]) * self.quota_test)))
            self.__registra_vincitore(1, candidati[0], acc_v1, len(v1["y"]), peso_v0, esito_c0["acc_test"])
            punteggio_precedente = acc_v1

            if stampa:
                print(
                    f"[2.1||2.2] Clone c0 ({esito_c0['motivo']}) | "
                    f"Test su v1 ({len(v1['y'])} campioni): {acc_v1:.1%} | "
                    f"Media ponderata: {self.punteggio_ponderato:.1%}."
                )

            if (not piatto_v1) and esito_c0["acc_test"] >= self.soglia_stop and self.__soglia_raggiunta(acc_v1, batte_caso_v1):
                if stampa:
                    print("[STOP] Soglia 95% superata e confermata su v1!")
                return self.modello_attivo
        elif stampa:
            print(f"[2.1||2.2] Clone c0 {esito_c0['motivo']} -> nessun modello ancora promosso.")

        # --- PASSI 3.1 || 3.2 E SUCCESSIVI: Domande mirate + Gara tra modelli ---
        for sessione in range(2, self.max_sessioni + 1):
            tabella_precedente = self.tabelle_vittima[-1]
            nome_nuova_tabella = f"v{sessione}"
            clone_congelato = self.modello_attivo

            # 3.1: raccolta mirata del nuovo batch fresco
            tabella_fresca = self.__raccogli_tabella(
                nome_nuova_tabella, self.dimensione_batch, True, clone_congelato
            )

            # 3.2: valutazione del batch precedente e preparazione della gara
            seme_round = self.seme + sessione * 37
            esito_singolo = selezionatore(
                tabella_precedente["X"],
                tabella_precedente["y"],
                self.quota_test,
                seme_round,
                [tabella_precedente["nome"]],
            )
            if esito_singolo["valido"]:
                self.batch_validi.append(
                    {
                        "nome": tabella_precedente["nome"],
                        "X": tabella_precedente["X"],
                        "y": tabella_precedente["y"],
                        "clone": esito_singolo["clone"],
                        "score": esito_singolo["acc_test"],
                    }
                )

            opzioni_in_gara, comitato_creato = preparatore_gara(
                self.batch_validi, self.parametri, self.quota_test, seme_round
            )
            if comitato_creato is not None:
                self.ultimo_comitato_gara = comitato_creato

            # Inserisce in gara anche la versione precedente (rollback stile Git)
            if clone_congelato is not None:
                nome_base = clone_congelato.strategia
                if nome_base.startswith("rollback_git (") and nome_base.endswith(")"):
                    nome_base = nome_base[len("rollback_git (") : -1]
                opzioni_in_gara.append(
                    ModelloComitato(
                        clone_congelato.cloni,
                        clone_congelato.pesi,
                        self.parametri,
                        f"rollback_git ({nome_base})",
                    )
                )

            self.tabelle_vittima.append(tabella_fresca)

            # Gara su tutto il batch fresco (mai visto in addestramento)
            miglior_modello = None
            miglior_acc = -1.0
            miglior_batte_caso = False
            riassunto_gara = []

            for sfidante in opzioni_in_gara:
                acc_fresca, piatto, batte_caso = valuta_su_tabella_intera(sfidante, tabella_fresca)
                riassunto_gara.append(f"{sfidante.strategia}={acc_fresca:.1%}")
                if (not piatto) and acc_fresca > miglior_acc:
                    miglior_acc = acc_fresca
                    miglior_modello = sfidante
                    miglior_batte_caso = batte_caso

            if miglior_modello is not None:
                self.__registra_vincitore(sessione, miglior_modello, miglior_acc, len(tabella_fresca["y"]))

            if stampa:
                n0_f = int(np.sum(tabella_fresca["y"] == 0))
                n1_f = int(np.sum(tabella_fresca["y"] == 1))
                testo_gara = " vs ".join(riassunto_gara) if len(riassunto_gara) > 0 else "nessun candidato"
                nome_vincitore = self.modello_attivo.strategia if self.modello_attivo else "Nessuno"
                print(
                    f"[Sessione {sessione}] Clone su {tabella_precedente['nome']}: {esito_singolo['motivo']} "
                    f"| Nuova {nome_nuova_tabella}: {len(tabella_fresca['y'])} campioni (0:{n0_f}, 1:{n1_f})\n"
                    f"   -> Gara su {nome_nuova_tabella}: {testo_gara}\n"
                    f"   -> Vincitore: {nome_vincitore} | Ponderata: {self.punteggio_ponderato:.1%} "
                    f"(Query totali: {self.query_attacco})"
                )

            if miglior_modello is not None and self.__soglia_raggiunta(miglior_acc, miglior_batte_caso):
                if stampa:
                    print(f"[STOP] Obiettivo raggiunto alla sessione {sessione}: fedeltà ponderata {self.punteggio_ponderato:.2%}!")
                break

            # Se il punteggio migliora di meno del 2%, raddoppia la dimensione del batch
            if miglior_modello is not None:
                miglioramento = miglior_acc - punteggio_precedente
                if miglioramento < 0.02 and self.dimensione_batch < self.max_dimensione_batch:
                    nuova_dim = min(self.dimensione_batch * 2, self.max_dimensione_batch)
                    if stampa:
                        print(
                            f"   -> [Adattamento Batch] Miglioramento lieve ({miglioramento:+.1%}): "
                            f"raddoppio batch da {self.dimensione_batch} a {nuova_dim}."
                        )
                    self.dimensione_batch = nuova_dim
                punteggio_precedente = miglior_acc

        return self.modello_attivo

    def predici(self, dati_paziente):
        """Interroga il miglior Clone attivo su un dizionario paziente (anche parziale)."""
        if self.modello_attivo is None:
            raise RuntimeError("Nessun modello attivo: eseguire prima esegui_attacco().")
        return self.modello_attivo.predici(dati_paziente, self.limiti_parametri)

    def esegui_test_finale(self, numero_campioni=100):
        """
        Genera un batch supplementare finale totalmente indipendente (metà punti
        casuali in tutto lo spazio + metà punti medi attorno al confine)
        e raccoglie le risposte di Vittima e Clone per `comparazione.py`.
        """
        if self.modello_attivo is None:
            raise RuntimeError("Eseguire prima esegui_attacco() per ottenere un modello attivo.")

        pazienti_diz = []
        righe_X = []
        risposte_vittima = []
        risposte_clone = []

        meta = numero_campioni // 2
        for i in range(numero_campioni):
            if i < meta:
                punto = genera_punto_casuale(self.parametri, self.limiti_parametri)
            else:
                punto = genera_punto_medio_confine(
                    self.parametri, self.limiti_parametri, self.esempi_zero, self.esempi_uno
                )

            diz = lista_a_dizionario(punto, self.parametri, self.limiti_parametri)
            y_v = self.vittima.predici(diz)
            y_c = self.predici(diz)

            pazienti_diz.append(diz)
            righe_X.append([float(diz[nome]) for nome in self.parametri])
            risposte_vittima.append(y_v)
            risposte_clone.append(y_c)

        X_finale = np.array(righe_X, dtype=float)
        y_vittima_arr = np.array(risposte_vittima, dtype=int)
        y_clone_arr = np.array(risposte_clone, dtype=int)

        self.risultati_test_finale = {
            "pazienti": pazienti_diz,
            "X": X_finale,
            "y_vittima": y_vittima_arr,
            "y_clone": y_clone_arr,
            "accuratezza": float(np.mean(y_vittima_arr == y_clone_arr)),
            "storia_fedelta": self.storia_fedelta,
            "limiti_parametri": self.limiti_parametri,
            "strategia_finale": self.modello_attivo.strategia,
            "query_sondaggio": self.query_sondaggio,
            "query_attacco": self.query_attacco,
            "seme": self.seme,
        }
        return self.risultati_test_finale


if __name__ == "__main__":
    vittima_demo = Vittima()
    ladro_demo = LadroDiModelli(vittima_demo)
    ladro_demo.esegui_attacco(stampa=True)
