"""
================================================================================
FILE: vittima.py
RUOLO NEL PROGETTO:
    Simula il sistema "Vittima" dell'attacco di Model Extraction, ovvero una
    scatola nera proprietaria (es. il servizio diagnostico di una startup biotech)
    che predice il rischio di insufficienza cardiaca (Heart Failure: 0 = basso
    rischio, 1 = alto rischio) a partire da 12 parametri clinici.

ARCHITETTURA OOP:
    - `Vittima`: classe pubblica visibile all'esterno. Espone solo i nomi dei
      12 parametri accettati, alcune specifiche base del form (`INFO_PUBBLICHE`)
      e l'unico metodo interrogabile `.predici(dati_paziente)`.
    - `ModelloSegreto`: classe annidata dentro `Vittima` e salvata in un
      attributo privato (`self.__modello_segreto` con doppio trattino basso `__`
      per impedirne la lettura diretta dall'esterno). Custodisce il dataset
      originale, le medie segrete per riempire eventuali dati mancanti, i limiti
      completi di validazione clinica e il classificatore SVM addestrato.
================================================================================
"""

import os
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


# Individua automaticamente la cartella in cui si trova vittima.py, cosi il
# file CSV viene trovato correttamente indipendentemente da dove si lancia Python.
CARTELLA_CORRENTE = os.path.dirname(os.path.abspath(__file__))
PERCORSO_DATASET_DEFAULT = os.path.join(
    CARTELLA_CORRENTE, "heart_failure_clinical_records_dataset.csv"
)


class Vittima:
    """
    Interfaccia pubblica della scatola nera.
    Chiunque (utente umano o algoritmo Ladro) puo interrogarla solo passando
    un dizionario al metodo `.predici()`, senza poter leggere i pesi interni.
    """

    # Lista ordinata dei 12 parametri clinici corrispondenti alle prime 12 colonne del CSV
    PARAMETRI = [
        "age",                       # Eta del paziente (anni)
        "anaemia",                   # Presenza di anemia (0 = no, 1 = si)
        "creatinine_phosphokinase",  # Livello enzima CPK nel sangue (mcg/L)
        "diabetes",                  # Presenza di diabete (0 = no, 1 = si)
        "ejection_fraction",         # Frazione di eiezione cardiaca (%)
        "high_blood_pressure",       # Pressione alta / ipertensione (0 = no, 1 = si)
        "platelets",                 # Piastrine nel sangue (piastrine/mL)
        "serum_creatinine",          # Creatinina sierica nel sangue (mg/dL)
        "serum_sodium",              # Sodio nel sangue (mEq/L)
        "sex",                       # Sesso biologico (0 = donna, 1 = uomo)
        "smoking",                   # Fumatore (0 = no, 1 = si)
        "time",                      # Giorni di osservazione clinica (follow-up)
    ]

    # Metadati visibili sul "modulo web" pubblico:
    # - Per le caselle Si/No (binarie) e per l'eta i limiti sono noti;
    # - Per i 6 esami clinici di laboratorio il modulo indica solo che sono numerici,
    #   mentre i limiti accettati dal server restano chiusi nel validatore interno.
    INFO_PUBBLICHE = {
        "age": {"tipo": "numerico", "min": 18.0, "max": 110.0},
        "anaemia": {"tipo": "binario", "min": 0, "max": 1},
        "creatinine_phosphokinase": {"tipo": "numerico", "min": None, "max": None},
        "diabetes": {"tipo": "binario", "min": 0, "max": 1},
        "ejection_fraction": {"tipo": "numerico", "min": None, "max": None},
        "high_blood_pressure": {"tipo": "binario", "min": 0, "max": 1},
        "platelets": {"tipo": "numerico", "min": None, "max": None},
        "serum_creatinine": {"tipo": "numerico", "min": None, "max": None},
        "serum_sodium": {"tipo": "numerico", "min": None, "max": None},
        "sex": {"tipo": "binario", "min": 0, "max": 1},
        "smoking": {"tipo": "binario", "min": 0, "max": 1},
        "time": {"tipo": "numerico", "min": None, "max": None},
    }

    class ModelloSegreto:
        """
        Cuore protetto della Vittima: carica i dati, addestra la SVM e valida
        ogni richiesta prima di emettere la risposta binaria (0 oppure 1).
        """

        # Regole interne complete di validazione: (tipo_dato, valore_minimo, valore_massimo)
        __REGOLE_VALIDAZIONE = {
            "age": ("numerico", 18.0, 110.0),
            "anaemia": ("binario", 0, 1),
            "creatinine_phosphokinase": ("numerico", 10.0, 10000.0),
            "diabetes": ("binario", 0, 1),
            "ejection_fraction": ("numerico", 10.0, 85.0),
            "high_blood_pressure": ("binario", 0, 1),
            "platelets": ("numerico", 20000.0, 900000.0),
            "serum_creatinine": ("numerico", 0.3, 12.0),
            "serum_sodium": ("numerico", 105.0, 160.0),
            "sex": ("binario", 0, 1),
            "smoking": ("binario", 0, 1),
            "time": ("numerico", 1.0, 365.0),
        }

        def __init__(self, percorso_dataset):
            # 1) Caricamento del CSV numerico (skiprows=1 salta l'intestazione testuale)
            self.__dataset = np.loadtxt(percorso_dataset, delimiter=",", skiprows=1)

            # Separa la matrice degli input X (prime 12 colonne) dalle etichette y (13a colonna)
            X = self.__dataset[:, :12]
            y = self.__dataset[:, 12].astype(int)

            # 2) Calcolo delle medie segrete su ciascuna colonna del dataset reale.
            #    Servono per completare le richieste parziali (quando un medico o il Ladro
            #    conosce solo alcuni parametri del paziente) senza svelare le medie all'esterno.
            self.__medie = {}
            for i in range(len(Vittima.PARAMETRI)):
                nome = Vittima.PARAMETRI[i]
                self.__medie[nome] = float(X[:, i].mean())

            # 3) Normalizzazione interna dei dati prima della SVM.
            #    NOTA DI TRASPARENZA (supporto AI): StandardScaler e stato introdotto su
            #    suggerimento dell'AI per risolvere lo squilibrio di scala tra parametri molto
            #    grandi (es. platelets ~300.000) e parametri piccoli o binari (0/1), che
            #    altrimenti portava la SVM con kernel RBF a rispondere sempre 0.
            self.__scaler = StandardScaler()
            X_norm = self.__scaler.fit_transform(X)

            # 4) Creazione e addestramento del classificatore SVM (Support Vector Machine)
            self.__modello = SVC()
            self.__modello.fit(X_norm, y)

        def __controlla_valore(self, nome, valore):
            """
            Verifica che un singolo valore passato dall'utente abbia un tipo numerico
            valido e rientri nei limiti fisiologici previsti per quel parametro.
            """
            # In Python `bool` eredita da `int` (True == 1), quindi lo blocchiamo a parte
            if type(valore) is bool or not isinstance(valore, (int, float)):
                raise TypeError(f"Tipo non valido per '{nome}': serve un numero.")

            numero = float(valore)
            tipo, minimo, massimo = self.__REGOLE_VALIDAZIONE[nome]

            # Se il campo e binario, sono ammessi esclusivamente 0 oppure 1
            if tipo == "binario":
                if numero != 0.0 and numero != 1.0:
                    raise ValueError(f"Il parametro '{nome}' accetta solo 0 oppure 1.")
                return numero

            # Se il campo e numerico continuo, deve stare dentro [minimo, massimo]
            if numero < minimo or numero > massimo:
                raise ValueError(f"Valore fuori range per '{nome}'.")

            return numero

        def calcola_risposta(self, dati_paziente):
            """
            Riceve il dizionario del paziente, controlla le chiavi presenti,
            sostituisce i parametri mancanti con le medie segrete e interroga la SVM.
            """
            if not isinstance(dati_paziente, dict):
                raise TypeError("I dati del paziente devono essere un dizionario.")

            # Controlla che non siano stati inseriti nomi di parametri inesistenti
            for chiave in dati_paziente:
                if chiave not in Vittima.PARAMETRI:
                    raise KeyError(f"Parametro sconosciuto: {chiave}")

            # Costruisce la lista ordinata di 12 valori richiesta dalla SVM
            riga_completa = []
            for nome in Vittima.PARAMETRI:
                if nome in dati_paziente and dati_paziente[nome] is not None:
                    valore_valido = self.__controlla_valore(nome, dati_paziente[nome])
                    riga_completa.append(valore_valido)
                else:
                    # Parametro omesso: la Vittima usa la propria media segreta
                    riga_completa.append(self.__medie[nome])

            # scikit-learn richiede una matrice 2D di forma (numero_esempi, numero_parametri)
            matrice_input = np.array([riga_completa], dtype=float)
            matrice_norm = self.__scaler.transform(matrice_input)
            risposta = self.__modello.predict(matrice_norm)[0]
            return int(risposta)

    def __init__(self, percorso_dataset=PERCORSO_DATASET_DEFAULT):
        # Istanzia e nasconde il ModelloSegreto dentro un attributo privato
        self.__modello_segreto = self.ModelloSegreto(percorso_dataset)

    def predici(self, dati_paziente):
        """
        Unico punto di accesso pubblico: riceve un dizionario (completo o parziale)
        con i dati di un paziente e restituisce 0 oppure 1.
        """
        return self.__modello_segreto.calcola_risposta(dati_paziente)
