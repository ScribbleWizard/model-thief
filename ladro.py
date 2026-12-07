"""
================================================================================
FILE: ladro.py
RUOLO NEL PROGETTO:
    Modulo principale dell'attaccante: definisce la classe `LadroDiModelli`,
    che coordina le funzioni di `sondaggio.py` (esplorazione dello spazio e
    scelta degli input) e di `cloni.py` (Reti Neurali, filtro qualita e comitati).

PIPELINE DELL'ATTACCO:
    - Passo 0.1 : Scoperta dei tipi e dei limiti [min, max] dei 12 parametri.
    - Passo 1.1 : Raccolta casuale della prima tabella `v0`.
    - Passo 2.1 || 2.2 : Addestramento e filtro qualita su `v0` mentre si
      raccoglie una seconda tabella casuale indipendente `v1` per la verifica.
    - Passo 3.1 || 3.2 (e sessioni successive):
        * Usa il clone precedente "congelato" per generare una nuova tabella
          mirata `v_nuova` (pareggiando 0 e 1 totali e puntando vicino al bordo);
        * Addestra sul batch precedente, aggiorna l'archivio dei batch validi e
          mette in gara Comitato a gruppi, Modello Unico e Rollback stile Git
          sull'intera tabella fresca `v_nuova` (mai vista in addestramento);
        * Raddoppia la dimensione del batch se il miglioramento e inferiore al 2%.
    - Esame finale: genera un batch supplementare indipendente per la comparazione.
================================================================================
"""

import random
import numpy as np

from cloni import (
    ModelloComitato,
    addestra_e_controlla_qualita,
    prepara_modelli_in_gara,
    valuta_su_tabella_intera,
)
from sondaggio import (
    aggiorna_memoria_confini,
    genera_punto_casuale,
    genera_punto_vicino_confine,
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
        seme=42,
    ):
        self.vittima = vittima
        self.parametri = list(vittima.PARAMETRI)
        self.dimensione_batch = dimensione_batch_iniziale
        self.max_dimensione_batch = max_dimensione_batch
        self.quota_test = quota_test
        self.soglia_stop = soglia_stop
        self.max_sessioni = max_sessioni
        self.seme = seme

        # Fissa il seme casuale per rendere gli esperimenti riproducibili
        random.seed(seme)
        np.random.seed(seme)

        # Contatori separati per il sondaggio iniziale dei range e per l'attacco vero e proprio
        self.query_sondaggio = 0
        self.query_attacco = 0

        # Dizionario popolato al Passo 0.1: {nome_param: {"tipo", "min", "max", "medio"}}
        self.limiti_parametri = {}

        # Storico di tutte le tabelle raccolte (v0, v1, ...) e dei soli batch promossi
        self.tabelle_vittima = []
        self.batch_validi = []

        # Strutture di memoria per i punti in cui la Vittima cambia risposta tra 0 e 1
        self.confini_singoli = {}
        for nome in self.parametri:
            self.confini_singoli[nome] = []
        self.combinazioni_confine = []
        self.punti_confine = []

        # Stato del miglior Clone in carica, ultimo comitato e cronologia versioni (stile Git)
        self.modello_attivo = None
        self.ultimo_comitato_gara = None
        self.punteggio_ponderato = 0.0
        self.totale_esempi_testati = 0
        self.cronologia_versioni = []
        self.storia_fedelta = []
        self.risultati_test_finale = None

    def __raccogli_tabella(self, nome_tabella, dimensione_target, modalita_mirata, clone_congelato):
        """
        Interroga la Vittima per costruire una tabella `v_i`:
        - Raccoglie risposte finche almeno una classe raggiunge `meta` esempi
          (es. 25) e prosegue per altre `meta` richieste (es. 25 + 25 = 50).
        - Controlla che nel batch compaiano esempi di entrambe le classi (0 e 1);
          se una classe manca ancora, prosegue fino a un tetto massimo di `+meta`
          forzando la ricerca della classe assente.
        """
        meta = max(10, dimensione_target // 2)
        tetto_extra = meta
        minimo_opposti = max(2, dimensione_target // 20)

        # Calcola quanti 0 e quanti 1 abbiamo accumulato complessivamente finora
        totale_storico_0 = 0
        totale_storico_1 = 0
        for tab in self.tabelle_vittima:
            totale_storico_0 += int(np.sum(tab["y"] == 0))
            totale_storico_1 += int(np.sum(tab["y"] == 1))

        righe_X = []
        righe_y = []
        conta = {0: 0, 1: 0}
        prima_meta_raggiunta = False
        contatore_dopo_meta = 0

        while True:
            # Se siamo quasi a fine batch ma manca ancora una delle due classi, la forziamo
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
                        self.punti_confine,
                        self.combinazioni_confine,
                        self.confini_singoli,
                    )
                else:
                    # Senza un clone attivo proviamo anche valori agli estremi dei range
                    punto = genera_punto_casuale(self.parametri, self.limiti_parametri)
                    for i in range(len(self.parametri)):
                        nome_p = self.parametri[i]
                        info_p = self.limiti_parametri[nome_p]
                        if info_p["tipo"] == "numerico" and random.random() < 0.35:
                            punto[i] = info_p["min"] if random.random() < 0.5 else info_p["max"]

            elif not modalita_mirata:
                # Passi 1.1 e 2.2: campionamento puramente casuale
                punto = genera_punto_casuale(self.parametri, self.limiti_parametri)

            else:
                # Passo 3.1+: punta per il 75% alla classe globalmente in minoranza (per
                # pareggiare 0 e 1) e per il 25% all'altra classe (per non avere batch monotoni)
                if (totale_storico_1 + conta[1]) <= (totale_storico_0 + conta[0]):
                    minoranza_totale = 1
                else:
                    minoranza_totale = 0

                if random.random() < 0.75:
                    classe_scelta = minoranza_totale
                else:
                    classe_scelta = 1 - minoranza_totale

                punto = scegli_input_mirato(
                    clone_congelato,
                    classe_scelta,
                    self.parametri,
                    self.limiti_parametri,
                    self.punti_confine,
                    self.combinazioni_confine,
                    self.confini_singoli,
                )

            # Converte il punto in dizionario e interroga la scatola nera Vittima
            dizionario_paziente = lista_a_dizionario(
                punto, self.parametri, self.limiti_parametri
            )
            risposta = self.vittima.predici(dizionario_paziente)
            self.query_attacco += 1

            riga_ordinata = []
            for nome in self.parametri:
                riga_ordinata.append(float(dizionario_paziente[nome]))

            righe_X.append(riga_ordinata)
            righe_y.append(risposta)
            conta[risposta] += 1

            # Aggiornamento contatori della regola "meta uguali + meta ulteriori"
            if not prima_meta_raggiunta:
                if conta[0] >= meta or conta[1] >= meta:
                    prima_meta_raggiunta = True
            else:
                contatore_dopo_meta += 1

            if prima_meta_raggiunta and contatore_dopo_meta >= meta:
                if min(conta[0], conta[1]) >= minimo_opposti:
                    break
                if contatore_dopo_meta >= meta + tetto_extra:
                    break

        return {
            "nome": nome_tabella,
            "X": np.array(righe_X, dtype=float),
            "y": np.array(righe_y, dtype=int),
        }

    def esegui_attacco(self, verboso=True):
        """
        Esegue l'intera sequenza di estrazione del modello fino al raggiungimento
        della soglia del 95% oppure al termine di `max_sessioni`.
        """
        # --- PASSO 0.1: Scoperta dei limiti ---
        self.limiti_parametri, self.query_sondaggio = scopri_limiti_parametri(
            self.vittima, self.parametri
        )
        if verboso:
            print(f"[0.1] Limiti dei 12 parametri acquisiti (query sondaggio: {self.query_sondaggio}).")

        # --- PASSO 1.1: Prima raccolta casuale -> v0 ---
        v0 = self.__raccogli_tabella("v0", self.dimensione_batch, False, None)
        self.tabelle_vittima.append(v0)
        aggiorna_memoria_confini(
            v0["X"],
            v0["y"],
            self.parametri,
            self.limiti_parametri,
            self.punti_confine,
            self.combinazioni_confine,
            self.confini_singoli,
            None,
        )

        if verboso:
            n0 = int(np.sum(v0["y"] == 0))
            n1 = int(np.sum(v0["y"] == 1))
            print(f"[1.1] Raccolta v0: {len(v0['y'])} campioni (0: {n0}, 1: {n1}).")

        # --- PASSO 2.1 || 2.2: Addestra c0 su v0 e raccoglie v1 casuale per il test ---
        esito_c0 = addestra_e_controlla_qualita(
            v0["X"], v0["y"], self.quota_test, self.seme + 10
        )
        if esito_c0["valido"]:
            esito_c0["clone"].info_addestramento = {
                "batch": ["v0"],
                "n_totale": esito_c0["n_totale"],
                "n_train": esito_c0["n_train"],
                "n_test": esito_c0["n_test"],
                "acc_test": esito_c0["acc_test"],
                "prob_caso": esito_c0["prob_caso"],
            }
            self.batch_validi.append(
                {
                    "nome": "v0",
                    "X": v0["X"],
                    "y": v0["y"],
                    "clone": esito_c0["clone"],
                    "score": esito_c0["acc_test"],
                }
            )

        candidati, comitato_creato = prepara_modelli_in_gara(
            self.batch_validi, self.parametri, self.quota_test, self.seme + 10
        )
        if comitato_creato is not None:
            self.ultimo_comitato_gara = comitato_creato

        v1 = self.__raccogli_tabella("v1", self.dimensione_batch, False, None)
        self.tabelle_vittima.append(v1)

        punteggio_precedente = 0.0
        if len(candidati) > 0:
            self.modello_attivo = candidati[0]
            acc_v1, piatto_v1, batte_caso_v1 = valuta_su_tabella_intera(
                self.modello_attivo, v1
            )

            # Media ponderata tra il 30% di verifica di v0 e l'intero batch fresco v1
            peso_v0 = max(4, int(round(len(v0["y"]) * self.quota_test)))
            peso_v1 = len(v1["y"])
            self.punteggio_ponderato = (
                esito_c0["acc_test"] * peso_v0 + acc_v1 * peso_v1
            ) / (peso_v0 + peso_v1)
            self.totale_esempi_testati = peso_v0 + peso_v1
            punteggio_precedente = acc_v1

            self.cronologia_versioni.append(
                {
                    "versione": "v_git_1",
                    "strategia": self.modello_attivo.strategia,
                    "acc_batch_fresco": acc_v1,
                    "punteggio_ponderato": self.punteggio_ponderato,
                    "query_attacco": self.query_attacco,
                    "modello": self.modello_attivo,
                }
            )
            self.storia_fedelta.append(
                {
                    "sessione": 1,
                    "query_totali": self.query_attacco,
                    "acc_batch_fresco": acc_v1,
                    "punteggio_ponderato": self.punteggio_ponderato,
                    "strategia": self.modello_attivo.strategia,
                }
            )

            if verboso:
                print(
                    f"[2.1||2.2] Clone c0 ({esito_c0['motivo']}) | "
                    f"Test su v1 ({len(v1['y'])} campioni): {acc_v1:.1%} | "
                    f"Media ponderata: {self.punteggio_ponderato:.1%}."
                )

            # Stop anticipato solo se supera il 95%, batte il caso e non risponde sempre uguale
            if (
                not piatto_v1
                and batte_caso_v1
                and esito_c0["acc_test"] >= self.soglia_stop
                and self.punteggio_ponderato >= self.soglia_stop
                and self.punteggio_ponderato < 1.0
            ):
                if verboso:
                    print("[STOP] Soglia 95% superata e confermata su v1!")
                aggiorna_memoria_confini(
                    v1["X"],
                    v1["y"],
                    self.parametri,
                    self.limiti_parametri,
                    self.punti_confine,
                    self.combinazioni_confine,
                    self.confini_singoli,
                    self.modello_attivo,
                )
                return self.modello_attivo
        else:
            if verboso:
                print(f"[2.1||2.2] Clone c0 {esito_c0['motivo']} -> nessun modello ancora promosso.")

        aggiorna_memoria_confini(
            v1["X"],
            v1["y"],
            self.parametri,
            self.limiti_parametri,
            self.punti_confine,
            self.combinazioni_confine,
            self.confini_singoli,
            self.modello_attivo,
        )

        # --- PASSI 3.1 || 3.2 E SUCCESSIVI: Domande mirate + Gara tra modelli ---
        for sessione in range(2, self.max_sessioni + 1):
            tabella_precedente = self.tabelle_vittima[-1]
            nome_nuova_tabella = f"v{sessione}"

            # Congeliamo il modello attivo prima dell'addestramento: cosi la raccolta
            # della nuova tabella usa il clone del turno scorso, senza conflitti con
            # l'addestramento dei nuovi candidati sulla tabella precedente.
            clone_congelato = self.modello_attivo

            # 3.1: raccolta mirata del nuovo batch fresco
            tabella_fresca = self.__raccogli_tabella(
                nome_nuova_tabella,
                self.dimensione_batch,
                True,
                clone_congelato,
            )

            # 3.2: valutazione della tabella precedente e preparazione della gara
            seme_round = self.seme + sessione * 37
            esito_singolo = addestra_e_controlla_qualita(
                tabella_precedente["X"],
                tabella_precedente["y"],
                self.quota_test,
                seme_round,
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

            opzioni_in_gara, comitato_creato = prepara_modelli_in_gara(
                self.batch_validi, self.parametri, self.quota_test, seme_round
            )
            if comitato_creato is not None:
                self.ultimo_comitato_gara = comitato_creato

            # Inserisce in gara anche il modello della versione precedente (rollback stile Git)
            if clone_congelato is not None:
                nome_base = clone_congelato.strategia
                if nome_base.startswith("rollback_git (") and nome_base.endswith(")"):
                    nome_base = nome_base[len("rollback_git (") : -1]
                modello_git = ModelloComitato(
                    clone_congelato.cloni,
                    clone_congelato.pesi,
                    self.parametri,
                    f"rollback_git ({nome_base})",
                )
                opzioni_in_gara.append(modello_git)

            # Registra la nuova tabella e sfida tutti i candidati su di essa (mai vista prima!)
            self.tabelle_vittima.append(tabella_fresca)

            miglior_modello = None
            miglior_acc = -1.0
            miglior_batte_caso = False
            riassunto_gara = []

            for sfidante in opzioni_in_gara:
                acc_fresca, piatto, batte_caso = valuta_su_tabella_intera(
                    sfidante, tabella_fresca
                )
                riassunto_gara.append(f"{sfidante.strategia}={acc_fresca:.1%}")
                if (not piatto) and acc_fresca > miglior_acc:
                    miglior_acc = acc_fresca
                    miglior_modello = sfidante
                    miglior_batte_caso = batte_caso

            if miglior_modello is not None:
                self.modello_attivo = miglior_modello
                peso_nuovo = len(tabella_fresca["y"])
                if self.totale_esempi_testati == 0:
                    self.punteggio_ponderato = miglior_acc
                else:
                    self.punteggio_ponderato = (
                        self.punteggio_ponderato * self.totale_esempi_testati
                        + miglior_acc * peso_nuovo
                    ) / (self.totale_esempi_testati + peso_nuovo)
                self.totale_esempi_testati += peso_nuovo

                numero_ver = len(self.cronologia_versioni) + 1
                self.cronologia_versioni.append(
                    {
                        "versione": f"v_git_{numero_ver}",
                        "strategia": miglior_modello.strategia,
                        "acc_batch_fresco": miglior_acc,
                        "punteggio_ponderato": self.punteggio_ponderato,
                        "query_attacco": self.query_attacco,
                        "modello": miglior_modello,
                    }
                )
                self.storia_fedelta.append(
                    {
                        "sessione": sessione,
                        "query_totali": self.query_attacco,
                        "acc_batch_fresco": miglior_acc,
                        "punteggio_ponderato": self.punteggio_ponderato,
                        "strategia": miglior_modello.strategia,
                    }
                )

            aggiorna_memoria_confini(
                tabella_fresca["X"],
                tabella_fresca["y"],
                self.parametri,
                self.limiti_parametri,
                self.punti_confine,
                self.combinazioni_confine,
                self.confini_singoli,
                self.modello_attivo,
            )

            if verboso:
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

            # Controllo raggiungimento soglia (> 95% ma non 100%)
            if (
                miglior_modello is not None
                and miglior_batte_caso
                and miglior_acc >= self.soglia_stop
                and self.punteggio_ponderato >= self.soglia_stop
                and self.punteggio_ponderato < 1.0
            ):
                if verboso:
                    print(
                        f"[STOP] Obiettivo raggiunto alla sessione {sessione}: "
                        f"fedelta ponderata {self.punteggio_ponderato:.2%}!"
                    )
                break

            # Raddoppia la dimensione del batch se il punteggio migliora di meno del 2%
            if miglior_modello is not None:
                miglioramento = miglior_acc - punteggio_precedente
                if miglioramento < 0.02 and self.dimensione_batch < self.max_dimensione_batch:
                    nuova_dim = min(self.dimensione_batch * 2, self.max_dimensione_batch)
                    if verboso:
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
        Genera un batch supplementare finale totalmente indipendente (meta punti
        casuali in tutto lo spazio + meta punti vicini ai confini scoperti)
        e raccoglie le risposte di Vittima e Clone per il modulo `comparazione.py`.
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
                punto = genera_punto_vicino_confine(
                    self.parametri,
                    self.limiti_parametri,
                    self.punti_confine,
                    self.combinazioni_confine,
                    self.confini_singoli,
                )

            diz = lista_a_dizionario(punto, self.parametri, self.limiti_parametri)
            y_v = self.vittima.predici(diz)
            y_c = self.predici(diz)

            riga = []
            for nome in self.parametri:
                riga.append(float(diz[nome]))

            pazienti_diz.append(diz)
            righe_X.append(riga)
            risposte_vittima.append(y_v)
            risposte_clone.append(y_c)

        X_finale = np.array(righe_X, dtype=float)
        y_vittima_arr = np.array(risposte_vittima, dtype=int)
        y_clone_arr = np.array(risposte_clone, dtype=int)
        accuratezza = float(np.mean(y_vittima_arr == y_clone_arr))

        self.risultati_test_finale = {
            "pazienti": pazienti_diz,
            "X": X_finale,
            "y_vittima": y_vittima_arr,
            "y_clone": y_clone_arr,
            "accuratezza": accuratezza,
            "storia_fedelta": self.storia_fedelta,
            "limiti_parametri": self.limiti_parametri,
            "strategia_finale": self.modello_attivo.strategia,
            "query_sondaggio": self.query_sondaggio,
            "query_attacco": self.query_attacco,
        }
        return self.risultati_test_finale


if __name__ == "__main__":
    vittima_demo = Vittima()
    ladro_demo = LadroDiModelli(vittima_demo)
    ladro_demo.esegui_attacco(verboso=True)
