"""
Script de vérification de la détection de fraude en production.

Usage :
    python tests/verify_fraud_detection.py

Ce script :
1. Se connecte au modèle MLflow en production (alias "prod")
2. Injecte des transactions de test connues (fraudes et légitimes)
3. Vérifie que les prédictions sont cohérentes
4. Affiche un rapport de résultats

Nécessite les variables d'environnement du .env (MLFLOW_TRACKING_URI, etc.)
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

# Ajouter le src au path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

load_dotenv(ROOT / ".env")

# ---------------------------------------------------------------------------
# Transactions de test avec labels connus
# ---------------------------------------------------------------------------

COLUMNS_TO_DROP = [
    "cc_num", "merchant", "first", "last", "street",
    "trans_num", "unix_time", "dob", "city", "state",
    "lat", "long", "merch_lat", "merch_long",
]

TEST_TRANSACTIONS = [
    {
        "label": "LEGIT_1 (courses, journée)",
        "expected_fraud": 0,
        "data": {
            "trans_num": "VERIFY_LEGIT_001",
            "cc_num": "4111111111111111",
            "merchant": "Super U",
            "category": "grocery_pos",
            "amt": 45.20,
            "city": "Paris", "state": "75",
            "trans_date_trans_time": "2021-06-15 10:30:00",
            "is_fraud": 0,
            "lat": 48.86, "long": 2.35,
            "merch_lat": 48.86, "merch_long": 2.35,
            "first": "Marie", "last": "Dupont",
            "street": "5 rue de la Paix",
            "unix_time": 1623748200, "dob": "1985-05-20",
            "gender": "F", "city_pop": 2000000, "job": "Engineer", "zip": 75001,
        },
    },
    {
        "label": "LEGIT_2 (restaurant, soir)",
        "expected_fraud": 0,
        "data": {
            "trans_num": "VERIFY_LEGIT_002",
            "cc_num": "4111111111111112",
            "merchant": "Le Petit Bistro",
            "category": "food_dining",
            "amt": 32.80,
            "city": "Lyon", "state": "69",
            "trans_date_trans_time": "2021-06-15 19:45:00",
            "is_fraud": 0,
            "lat": 45.75, "long": 4.83,
            "merch_lat": 45.75, "merch_long": 4.83,
            "first": "Pierre", "last": "Martin",
            "street": "12 place Bellecour",
            "unix_time": 1623782700, "dob": "1978-03-10",
            "gender": "M", "city_pop": 500000, "job": "Teacher", "zip": 69001,
        },
    },
    {
        "label": "FRAUD_1 (montant élevé, nuit)",
        "expected_fraud": 1,
        "data": {
            "trans_num": "VERIFY_FRAUD_001",
            "cc_num": "9999999999999999",
            "merchant": "crypto_exchange_xyz",
            "category": "misc_net",
            "amt": 4999.99,
            "city": "Unknown", "state": "XX",
            "trans_date_trans_time": "2021-06-16 03:22:00",
            "is_fraud": 1,
            "lat": 0.0, "long": 0.0,
            "merch_lat": 0.0, "merch_long": 0.0,
            "first": "John", "last": "Unknown",
            "street": "1 Fraud Lane",
            "unix_time": 1623810120, "dob": "1990-01-01",
            "gender": "M", "city_pop": 1, "job": "unknown", "zip": 0,
        },
    },
    {
        "label": "FRAUD_2 (montant très élevé, nuit)",
        "expected_fraud": 1,
        "data": {
            "trans_num": "VERIFY_FRAUD_002",
            "cc_num": "8888888888888888",
            "merchant": "luxury_online_store",
            "category": "shopping_net",
            "amt": 9876.54,
            "city": "Unknown", "state": "XX",
            "trans_date_trans_time": "2021-06-16 02:05:00",
            "is_fraud": 1,
            "lat": 0.0, "long": 0.0,
            "merch_lat": 0.0, "merch_long": 0.0,
            "first": "Alice", "last": "Fakename",
            "street": "999 Hack Street",
            "unix_time": 1623805500, "dob": "1995-12-31",
            "gender": "F", "city_pop": 10, "job": "unknown", "zip": 0,
        },
    },
]


def preprocess(transaction: dict) -> pd.DataFrame:
    """Nettoie une transaction pour l'inférence."""
    from fraud_detection.data.data_transformer import clean_data
    df = pd.DataFrame([transaction])
    return clean_data(df, columns_to_drop=COLUMNS_TO_DROP)


def run_verification():
    from fraud_detection.configuration import get_mlflow_config, load_config
    from fraud_detection.models.inference_model import InferenceModel

    config = load_config()
    mlflow_conf = get_mlflow_config(config)

    tracking_uri = mlflow_conf.get("tracking_uri")
    model_name = mlflow_conf.get("model_name")
    prod_alias = mlflow_conf.get("prod_alias", "prod")
    experiment_name = mlflow_conf.get("experiment_name")

    print("=" * 60)
    print("VERIFICATION DETECTION FRAUDE")
    print("=" * 60)
    print(f"MLflow URI  : {tracking_uri}")
    print(f"Modele      : {model_name} (alias={prod_alias})")
    print(f"Experience  : {experiment_name}")
    print()

    print("Chargement du modele en production...")
    inference = InferenceModel(
        mlflow_tracking_uri=tracking_uri,
        experiment_name=experiment_name,
    )
    loaded = inference.load_production_model(model_name=model_name, alias_prod=prod_alias)
    if not loaded:
        print("[ECHEC] Impossible de charger le modele de production")
        sys.exit(1)

    print(f"Modele charge : {inference.get_model_info()}")
    print()

    results = []
    for test_case in TEST_TRANSACTIONS:
        label = test_case["label"]
        expected = test_case["expected_fraud"]
        transaction = test_case["data"]

        try:
            features = preprocess(transaction)
            preds, scores = inference.predict(features)

            if preds is None:
                print(f"[ERREUR] {label} — prediction impossible")
                results.append({"label": label, "expected": expected, "predicted": None, "score": None, "ok": False})
                continue

            pred_value = int(np.asarray(preds).ravel()[0])
            if scores is not None:
                fraud_score = float(np.asarray(scores).ravel()[0])
                is_fraud_pred = 1 if fraud_score >= 0.5 else 0
            else:
                fraud_score = float(pred_value)
                is_fraud_pred = pred_value

            ok = is_fraud_pred == expected
            status = "OK" if ok else "ECHEC"
            results.append({"label": label, "expected": expected, "predicted": is_fraud_pred, "score": fraud_score, "ok": ok})

            print(f"[{status}] {label}")
            print(f"       Score fraude : {fraud_score:.4f} | Predit : {is_fraud_pred} | Attendu : {expected}")

        except Exception as exc:
            print(f"[ERREUR] {label} — {exc}")
            results.append({"label": label, "expected": expected, "predicted": None, "score": None, "ok": False})

    print()
    print("=" * 60)
    passed = sum(1 for r in results if r["ok"])
    total = len(results)
    print(f"RESULTATS : {passed}/{total} tests passes")

    fraud_tests = [r for r in results if r["expected"] == 1]
    legit_tests = [r for r in results if r["expected"] == 0]
    fraud_ok = sum(1 for r in fraud_tests if r["ok"])
    legit_ok = sum(1 for r in legit_tests if r["ok"])

    print(f"  Fraudes detectees    : {fraud_ok}/{len(fraud_tests)}")
    print(f"  Legitimes correctes  : {legit_ok}/{len(legit_tests)}")
    print("=" * 60)

    if passed < total:
        print()
        print("[ATTENTION] Des transactions n'ont pas ete correctement classifiees.")
        print("Verifiez le modele en production ou les seuils de decision.")
        sys.exit(1)
    else:
        print()
        print("Toutes les transactions sont correctement classifiees.")


if __name__ == "__main__":
    run_verification()
