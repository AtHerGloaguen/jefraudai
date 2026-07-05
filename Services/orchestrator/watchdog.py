"""
Orchestrateur watchdog pour les services Producer et Consumer.

Surveille l'état des services Docker et les redémarre en cas de panne.

Usage :
    python Services/orchestrator/watchdog.py

Variables d'environnement :
    CHECK_INTERVAL_SECONDS   Intervalle de vérification (défaut: 30)
    MAX_RESTART_ATTEMPTS     Tentatives max avant abandon (défaut: 5)
    PRODUCER_SERVICE         Nom du conteneur Producer (défaut: jefraudai_producer)
    CONSUMER_SERVICE         Nom du conteneur Consumer (défaut: jefraudai_consumer)
"""
import logging
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [WATCHDOG] %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

CHECK_INTERVAL = int(os.getenv("CHECK_INTERVAL_SECONDS", "30"))
MAX_RESTARTS = int(os.getenv("MAX_RESTART_ATTEMPTS", "5"))
PRODUCER_NAME = os.getenv("PRODUCER_SERVICE", "jefraudai_producer")
CONSUMER_NAME = os.getenv("CONSUMER_SERVICE", "jefraudai_consumer")


@dataclass
class ServiceState:
    name: str
    restart_count: int = 0
    last_status: str = "unknown"
    failures: list = field(default_factory=list)


def get_container_status(container_name: str) -> str:
    """Retourne le statut d'un conteneur Docker ('running', 'exited', 'unknown')."""
    try:
        result = subprocess.run(
            ["docker", "inspect", "--format", "{{.State.Status}}", container_name],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 0:
            return result.stdout.strip()
        return "not_found"
    except (subprocess.TimeoutExpired, FileNotFoundError) as exc:
        logger.warning("Impossible d'inspecter %s : %s", container_name, exc)
        return "error"


def restart_container(container_name: str) -> bool:
    """Redémarre un conteneur Docker. Retourne True si succès."""
    logger.info("Redémarrage de %s ...", container_name)
    try:
        result = subprocess.run(
            ["docker", "restart", container_name],
            capture_output=True, text=True, timeout=60,
        )
        if result.returncode == 0:
            logger.info("%s redémarré avec succès", container_name)
            return True
        logger.error("Échec redémarrage %s : %s", container_name, result.stderr.strip())
        return False
    except (subprocess.TimeoutExpired, FileNotFoundError) as exc:
        logger.error("Erreur lors du redémarrage de %s : %s", container_name, exc)
        return False


def check_and_restart(state: ServiceState) -> None:
    """Vérifie l'état d'un service et le redémarre si nécessaire."""
    status = get_container_status(state.name)
    state.last_status = status

    if status == "running":
        if state.restart_count > 0:
            logger.info("%s est de nouveau opérationnel", state.name)
        return

    if status == "not_found":
        logger.warning("%s introuvable — service non démarré ou supprimé", state.name)
        return

    logger.warning("%s est dans l'état '%s'", state.name, status)

    if state.restart_count >= MAX_RESTARTS:
        logger.error(
            "%s a dépassé le nombre maximal de redémarrages (%d). Intervention manuelle requise.",
            state.name, MAX_RESTARTS,
        )
        state.failures.append(f"Dépassement MAX_RESTARTS={MAX_RESTARTS} — statut={status}")
        return

    success = restart_container(state.name)
    if success:
        state.restart_count += 1
        logger.info("%s redémarré (%d/%d)", state.name, state.restart_count, MAX_RESTARTS)
    else:
        state.failures.append(f"Échec redémarrage — statut={status}")


def print_status(services: list[ServiceState]) -> None:
    """Affiche l'état récapitulatif de tous les services."""
    logger.info("-" * 50)
    for s in services:
        logger.info(
            "%-30s statut=%-12s restarts=%d/%d",
            s.name, s.last_status, s.restart_count, MAX_RESTARTS,
        )
    logger.info("-" * 50)


def main():
    logger.info("Watchdog démarré (interval=%ds, max_restarts=%d)", CHECK_INTERVAL, MAX_RESTARTS)
    logger.info("Services surveillés : %s, %s", PRODUCER_NAME, CONSUMER_NAME)

    services = [
        ServiceState(name=PRODUCER_NAME),
        ServiceState(name=CONSUMER_NAME),
    ]

    iteration = 0
    while True:
        iteration += 1
        logger.info("Vérification #%d", iteration)

        for service in services:
            check_and_restart(service)

        # Affichage récapitulatif toutes les 10 itérations
        if iteration % 10 == 0:
            print_status(services)

        # Arrêt si tous les services ont épuisé leurs tentatives
        all_exhausted = all(s.restart_count >= MAX_RESTARTS and s.last_status != "running" for s in services)
        if all_exhausted:
            logger.critical("Tous les services ont épuisé leurs tentatives de redémarrage. Arrêt du watchdog.")
            sys.exit(1)

        time.sleep(CHECK_INTERVAL)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.info("Watchdog arrêté manuellement")
        sys.exit(0)
