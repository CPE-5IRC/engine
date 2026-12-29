# engine

Back-end de régulation. Il reçoit les données des capteurs, prévoit les flux et pilote les feux avec des agents de RL multi-agent.

## État

| Dossier | Contenu |
| -- | -- |
| `src/tempo_engine/control` | Contrôleurs de feux de référence (actuated, max pressure, rouge au repos), sans apprentissage |
| `src/tempo_engine/control/timetable.py` | Plan de feux joué à la seconde, avec de petites corrections locales |
| `src/tempo_engine/control/planner.py` | Planificateur prédictif, qui échange des prévisions entre carrefours |
| `src/tempo_engine/control/learned` | Contrôleurs appris, en trois niveaux séparés |
| `training` | Entraînement et comparaison, paquet séparé qu'aucun service n'importe |

Les services (`control`, `telemetry`, `routing`, `trip-patterns`) ne sont pas encore écrits.

## Une seule interface pour tous les contrôleurs

Un contrôleur reçoit la carte de la ville et la dernière mesure des capteurs, puis rend une phase par carrefour. Un contrôleur local ignore ses voisins, un contrôleur communicant les utilise. La sécurité ne dépend jamais de lui, elle est appliquée par le contrôleur local du carrefour.

## Prévoir, planifier, corriger

Le meilleur contrôleur à ce jour ne contient pas de réseau de neurones. Il assemble deux étages.

1. **Le jumeau numérique prépare le plan.** `tempo-optimise` cherche hors ligne les décalages et les durées de vert de tout le quartier. Chaque ville simulée en parallèle essaie un autre plan, et chaque carrefour n'est jugé que sur le trafic qui l'entoure.
2. **Chaque carrefour prévoit et ajuste.** Toutes les 5 secondes, il déroule 90 secondes de trafic pour 36 programmes de feux. Il compte l'attente, l'énergie des arrêts, les piétons et les rues pleines. Il annonce à ses voisins les véhicules qu'il va leur envoyer. Il ne quitte le plan que si le gain prévu est net, et il y revient toujours.

La correction reste nécessaire, car aucun modèle ne devine exactement ce que fera un conducteur.

## Trois niveaux de modèle

Chaque niveau reprend le précédent et n'ajoute qu'une capacité. Ils partagent les capteurs, la récompense et l'entraînement, leurs résultats se comparent donc directement.

| Niveau | Fichier | Ce qu'il ajoute |
| -- | -- | -- |
| `local` | `local.py` | Un carrefour décide seul, avec ce que ses capteurs voient maintenant |
| `predictive` | `predictive.py` | Il garde 2 minutes de mesures et prévoit les arrivées de la minute qui vient |
| `communicating` | `communicating.py` | Les carrefours voisins échangent des messages appris avant de prévoir et de décider |

La prévision s'entraîne sur les comptages que le carrefour mesure ensuite lui-même. Elle corrige le débit moyen des 10 dernières minutes.

## Tests

```bash
uv sync
uv run pytest
```
