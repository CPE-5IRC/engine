# Tempo · Entraîner et rejouer les politiques de feux

Cette branche regroupe les essais de Quentin sur SUMO. Pour commencer, rejouer **PPO + GAT, coût piéton ×4 et pénalité de blocage en aval**, face au pilote réactif. Pour comparer une nouvelle idée sur plusieurs graines, partir aussi du **PPO + GAT ×2**. [Bilan, résultats et limites](docs/RESULTATS.md).

## 1. Installer dans un nouveau dossier

Avec Git et [uv](https://docs.astral.sh/uv/), cloner les deux branches côte à côte. Utiliser un dossier distinct pour conserver les branches de Mathis ouvertes. Les deux environnements Python 3.12 isolent PyTorch et SUMO. Aucun service externe à lancer.

~~~sh
git clone -b quentin/sumo-simulation https://github.com/CPE-5IRC/simulation.git simulation
git clone -b quentin/rl-training https://github.com/CPE-5IRC/engine.git engine
cd simulation
uv sync --locked
cd ../engine/training
uv sync --locked
uv run --locked python -m pytest -q
~~~

Toutes les commandes suivantes partent de `engine/training`. Les résultats restent dans `runs/`, hors Git.

## 2. Voir et mesurer le même trafic avec deux pilotes

~~~sh
uv run --locked python -m tempo_training demo
uv run --locked python -m tempo_training evaluate
~~~

Ouvrir le fichier `index.html` dont le chemin est affiché, par défaut `runs/demo/models/ppo-gat-ped4-aval-800/index.html`. Cliquer sur **Comparer**. La carte et les départs demandés sont vérifiés identiques. Les trajectoires peuvent diverger. La vue montre la vérité simulée, plus riche que les mesures de l’agent. Un navigateur récent avec décompression gzip intégrée suffit.

`evaluate` enregistre les trajectoires agrégées par scénario, les attentes, le coût et les émissions dans `runs/evaluation/`. Sur la démo, vérifier les **285 voitures et 31 piétons** et comparer au [tableau de contrôle](docs/RESULTATS.md). Pour une journée synthétique plus lourde, lancer `uv run --locked python -m tempo_training day`. Les 24 h sont comprimées en 4 800 s de demande puis vidange. `--rate 6800` sert à provoquer une surcharge.

## 3. Changer de champion

`demo`, `day` et `evaluate` acceptent `--weights`. Les [poids](models) contiennent les paramètres du réseau, la variante, la graine et le budget. Aucun optimiseur ni ancien dossier de résultats nécessaire.

| Fichier dans models/ | Variante pour train --arm | Graine | Épisodes |
|---|---|---:|---:|
| ppo-gat-ped4-aval-800.pt | blocked | 208101 | 800 |
| ppo-gat-ped2-672.pt | gat2 | 112137 | 672 |
| ppo-gat-ped2-aval-480.pt | blocked2 | 8101 | 480 |
| ppo-gat-ped4-480.pt | gat4 | 14155 | 480 |
| ppo-local-ped4-800.pt | local4 | 114155 | 800 |
| ppo-gat-progressif-576.pt | progressive | 212137 | 576 |
| ppo-gat-historique-576.pt | ancien GAT, relecture | 5106 | 576 |
| ppo-local-historique-384.pt | ancien PPO local, relecture | 2043 | 384 |

~~~sh
uv run --locked python -m tempo_training demo --weights models/ppo-gat-historique-576.pt
uv run --locked python -m tempo_training evaluate --weights models/ppo-gat-ped2-672.pt --split validation
uv run --locked python -m tempo_training evaluate --split test
uv run --locked python -m tempo_training evaluate --split fresh
~~~

Les six villes de validation servent à choisir une sauvegarde. `test` et `fresh` couvrent chacun 15 autres villes à trois charges. Ces jeux ont déjà servi aux études. Réserver de nouvelles graines pour confirmer une hypothèse. Les deux anciens modèles passent par les règles actuelles, y compris la priorité piétonne. Ils ne reproduisent pas l’ancien moteur.

## 4. Relancer un apprentissage

~~~sh
uv run --locked python -m tempo_training train
uv run --locked python -m tempo_training train --arm blocked --seed 208101 --episodes 800
uv run --locked python -m tempo_training evaluate --weights runs/train-208101-800/blocked/step-800.pt --split validation
~~~

La première commande effectue un essai technique de 20 épisodes. La deuxième reprend le protocole du candidat de démonstration depuis son initialisation. Pour reproduire la sélection des autres variantes, entraîner jusqu’à 800 et évaluer le fichier `step-N.pt` au palier du tableau. Changer `--seed` pour un essai indépendant. Une commande identique reprend la dernière sauvegarde du même dossier. Le plan, les statistiques par mise à jour et les poids intermédiaires sont conservés. Une réexécution après modification du simulateur ou sur une autre machine peut diverger.

**Pourquoi seulement 800 épisodes ?** Chaque épisode nécessite de générer puis de simuler le trafic dans SUMO, ce qui rend les longues campagnes coûteuses. Nous avons aussi observé des dégradations en prolongeant certains entraînements, parfois avant 800 épisodes. Nous avons donc préféré multiplier les graines et conserver les paliers intermédiaires. Le budget de 800 est un compromis expérimental. Les essais ne démontrent pas un seuil de dégradation systématique à 801 épisodes.

## Comment ça marche

1. [Plan des épisodes](tempo_training/learning/curriculum.py) et [configuration](tempo_training/learning/campaign.py). Les 16 démonstrations du réactif précèdent 196 lots de quatre épisodes PPO. Le [jeu de départ](configs/batches.json) fixe les tirages historiques. Chaque lot comprend trois cas tirés de ce jeu et une métropole. La graine mélange les lots et les taux de guidage.
2. [Politique locale](tempo_training/models/policy.py) et [attention GAT](tempo_training/models/graph_policy.py). Chaque carrefour choisit parmi les actions autorisées. Les carrefours partagent les mêmes paramètres. Le GAT pondère les messages des voisins directs. Les boucles en pied de feu et à 20 m renseignent les passages. Le simulateur impose les transitions et gère les traversées compatibles.
3. [PPO](tempo_training/learning/ppo.py) et [récompenses](tempo_training/learning/rewards.py). Imitation initiale puis auxiliaire décroissant, avantage tenant compte du temps entre décisions, arrêt des mises à jour trop éloignées de la politique courante. ×2 et ×4 pondèrent le coût piéton pendant l’apprentissage. La pénalité aval ajoute deux unités par voie bloquée et par seconde. Ces mesures internes ne sont pas des entrées du réseau.
4. [Évaluation appariée](tempo_training/evaluation/compare.py). Même demande, même taux de guidage et même coût commun pour tous. La priorité piétonne à 45 s ne garantit pas la traversée à 45 s. Les dégagements de sécurité peuvent la retarder. Une simulation invalide empêche la publication d’une moyenne sur les seuls cas favorables.
5. [Lecteur](tempo_training/replay) et [autres expériences](tempo_training/experiments). Les briques exploratoires incluent observations temporelles, SAC, A2C et contraintes de Lagrange. Les six variantes du tableau sont celles prises en charge pour un entraînement complet par cette commande.

Le [simulateur](https://github.com/CPE-5IRC/simulation/tree/quentin/sumo-simulation) tourne dans un processus distinct et échange des messages JSON. Le code de production du moteur reste indépendant de ce laboratoire.
