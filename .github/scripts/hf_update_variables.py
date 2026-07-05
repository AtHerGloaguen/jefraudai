"""
Met à jour les variables d'environnement (non-sensibles) des HuggingFace Spaces.

Contrairement aux secrets, les variables GitHub (vars.*) sont visibles dans les logs
et ne doivent contenir que des valeurs de configuration non-sensibles.

Usage :
    python .github/scripts/hf_update_variables.py

Variables d'environnement requises :
    HF_TOKEN        : token HuggingFace avec accès write aux Spaces
    HF_ORG          : organisation ou utilisateur HuggingFace (défaut: jefraudai)

Variables synchronisées vers les Spaces :
    Toutes les variables d'environnement listées dans VARIABLE_NAMES.
"""
import os
import sys

try:
    from huggingface_hub import HfApi
except ImportError:
    print("[ERROR] huggingface_hub n'est pas installé. Lancer : pip install huggingface_hub")
    sys.exit(1)

HF_TOKEN = os.environ.get("HF_TOKEN")
HF_ORG   = os.environ.get("HF_ORG", "jefraudai")

# Variables non-sensibles à synchroniser vers les Spaces
# Adapter la liste selon les besoins de chaque Space
SPACE_VARIABLES: dict[str, list[str]] = {
    "Producer": [
        "KAFKA_BOOTSTRAP_SERVERS",
        "KAFKA_TOPIC",
        "API_URL",
        "POLL_INTERVAL_SECONDS",
    ],
    "consumer": [
        "KAFKA_BOOTSTRAP_SERVERS",
        "KAFKA_TOPIC_IN",
        "KAFKA_TOPIC_OUT",
        "KAFKA_GROUP_ID",
        "KAFKA_AUTO_OFFSET_RESET",
        "MLFLOW_TRACKING_URI",
        "MLFLOW_MODEL_NAME",
        "MLFLOW_EXPERIMENT_NAME",
        "MLFLOW_PROD_ALIAS",
        "ALERT_TO",
        "SMTP_USER",
    ],
}


def update_space_variables(api: HfApi, space_id: str, variables: dict[str, str]) -> bool:
    """Met à jour les variables d'un Space HuggingFace."""
    if not variables:
        print(f"  [SKIP] Aucune variable à mettre à jour pour {space_id}")
        return True

    try:
        api.add_space_variable(repo_id=space_id, key=list(variables.keys()), value=list(variables.values()))
        for key, val in variables.items():
            print(f"  [OK] {key} = {val}")
        return True
    except TypeError:
        # Fallback : mise à jour une par une si l'API ne supporte pas le batch
        success = True
        for key, val in variables.items():
            try:
                api.add_space_variable(repo_id=space_id, key=key, value=val)
                print(f"  [OK] {key} = {val}")
            except Exception as exc:
                print(f"  [ERREUR] {key} : {exc}")
                success = False
        return success
    except Exception as exc:
        print(f"  [ERREUR] Mise à jour du Space {space_id} : {exc}")
        return False


def main():
    if not HF_TOKEN:
        print("[ERROR] HF_TOKEN non défini")
        sys.exit(1)

    api = HfApi(token=HF_TOKEN)
    overall_success = True

    for service_name, var_names in SPACE_VARIABLES.items():
        space_id = f"{HF_ORG}/{service_name}"
        print(f"\nMise a jour de {space_id} :")

        # Collecter les variables depuis l'environnement courant
        variables = {}
        for name in var_names:
            val = os.environ.get(name)
            if val:
                variables[name] = val
            else:
                print(f"  [WARN] {name} non defini dans l'environnement, ignore")

        if not update_space_variables(api, space_id, variables):
            overall_success = False

    if not overall_success:
        print("\n[WARN] Certaines mises a jour ont echoue.")
        sys.exit(1)

    print("\nToutes les variables ont ete mises a jour avec succes.")


if __name__ == "__main__":
    main()
