# training

Entraîne et compare les contrôleurs de feux sur la simulation. Aucun service d'`engine` n'importe ce paquet.

Le dépôt `simulation` doit être cloné à côté d'`engine`.

```bash
cd training
uv sync
uv run tempo-train configs/junction.toml runs/junction-1
uv run tempo-evaluate configs/junction.toml --model runs/junction-1/policy.pt
```

Un seul entraînement ne prouve rien, le résultat change avec la graine. Pour comparer sérieusement, il faut en entraîner plusieurs et les donner tous à l'évaluation.

```bash
for k in 0 1 2; do uv run tempo-train configs/lyon6.toml runs/lyon6-seed$k --set seed=$k; done
uv run tempo-evaluate configs/lyon6.toml --scale 0.5 0.75 1 --output runs/lyon6.html \
  --model runs/lyon6-seed0/policy.pt --model runs/lyon6-seed1/policy.pt --model runs/lyon6-seed2/policy.pt
uv run tempo-replay configs/lyon6.toml runs/replay.html --model runs/lyon6-seed0/policy.pt --scale 0.75
```

`tempo-evaluate` écrit un rapport HTML, avec l'écart au plan fixe et son intervalle. `tempo-replay` montre le plan fixe et le modèle côte à côte sur le même trafic.

Quatre scénarios sont fournis. `junction.toml` et `six_junctions.toml` utilisent des villes générées. `lyon6.toml` utilise un quartier réel, à construire d'abord dans `simulation` avec `uv run tempo-district configs/lyon6.toml districts/lyon6`. `lyon6_changes.toml` reprend ce quartier avec des jours très différents.

L'option `--scale` multiplie le trafic, pour comparer les contrôleurs à plusieurs niveaux de charge. La référence, `fixed`, est le plan de feux de la ville elle-même, sans aucun ordre d'`engine`.

## Chercher un plan sur le jumeau numérique

```bash
uv run tempo-optimise configs/lyon6.toml plans/x050.pt --scale 0.5 --cycles 90 --halve --generations 40 --stop 7 --minutes 30
uv run tempo-optimise configs/lyon6.toml plans/lyon6.pt --scale 0.75 --start plans/x050.pt --generations 30 --stop 10 --minutes 35
uv run tempo-evaluate configs/lyon6.toml --scale 0.5 0.75 1 --planner --plan plans/lyon6.pt --output runs/lyon6.html
uv run tempo-replay configs/lyon6.toml runs/duel.html --plan plans/lyon6.pt --scale 0.75
```

`plans/lyon6.pt` est le plan trouvé ainsi. Il sert à toutes les charges, un plan par niveau de trafic n'apportait rien de plus.

## Quand la ville ne ressemble plus au plan

C'est là que le RL se justifie. `lyon6_changes.toml` tire chaque jour un niveau de trafic entre 50 et 100 %, une demande de 8 h, de midi ou de 18 h, des habitudes de déplacement différentes et, trois jours sur dix, une rue fermée. Personne ne règle les feux à la main entre deux jours.

```bash
uv run tempo-train configs/lyon6_changes.toml runs/rl-s0 --plan plans/lyon6.pt --set seed=0
uv run tempo-assess configs/lyon6_changes.toml runs/validation.json --plan plans/lyon6.pt --days 256 --relay rl=runs/rl-s0/policy.pt
uv run tempo-replay configs/lyon6_changes.toml runs/replay.html --plan plans/lyon6.pt --relay runs/rl-s0/policy.pt --scale 0.7
```

`tempo-assess` rejoue les mêmes jours pour chaque contrôleur, avec des rues fermées jamais vues à l'entraînement. `--relay` joue le RL avec le planificateur en trafic dense, `--model` le joue seul. L'option `--final` utilise d'autres jours, à garder pour la fin. Un entraînement prend environ 10 min sur une RTX 4070 SUPER.

### La solution retenue

Le RL décide tant que le trafic est fluide, le planificateur prend la main quand il devient dense. La ville mesure ce trafic à ses entrées, sur 5 min. Le seuil est à 75 % de la demande de référence, choisi sur les jours de validation.

Le RL est une seule politique, partagée par tous les carrefours, qui choisit la phase toutes les 5 s. Elle voit ses capteurs, ses deux dernières minutes, la place qui reste dans les rues, le plan de la ville et les messages de ses voisins. Elle est récompensée quand le coût baisse chez elle, chez ses voisins et dans toute la ville. Le coût est le temps perdu par les véhicules, attente à l'entrée comprise, plus la moitié de l'attente des piétons.

### Résultat

256 jours neufs, qui n'ont servi à aucun choix. Moyenne de trois graines, écart de coût et son intervalle à 95 %.

| Jours | Planificateur contre plan fixe | RL et planificateur contre plan fixe | Apport du RL |
| -- | -- | -- | -- |
| Tous | −30,6 % (−33,0 à −28,1) | **−32,9 %** (−35,4 à −30,4) | **−3,3 %** (−4,0 à −2,5) |
| Trafic léger | −30,6 % | −36,3 % | −8,1 % (−8,5 à −7,7) |
| Trafic moyen | −36,5 % | −40,1 % | −5,6 % (−7,1 à −4,2) |
| Trafic dense | −26,9 % | −26,8 % | +0,1 % (−0,6 à +1,0) |
| Une rue fermée | −38,9 % | −41,2 % | −3,7 % (−4,7 à −2,8) |

- L'apport du RL est petit mais démontré. Les trois graines donnent −3,6, −3,3 et −2,9 %.
- Les piétons attendent 12,2 s en moyenne, contre 13,8 s avec le planificateur et 18,5 s avec le plan fixe.
- En contrepartie, il y a 6,5 % d'arrêts de plus qu'avec le planificateur seul.
- **Le RL seul ne suffit pas.** Il gagne 8,8 % en trafic léger, mais perd 5,9 % en trafic dense. Sur l'ensemble des jours, son écart avec le planificateur n'est pas démontré, ni ici (−0,7 %) ni sur les 256 jours du premier test final (−1,8 %). L'aiguillage a été ajouté après ce premier test, d'où un second lot de jours neufs.

### Ce qui a été essayé

Écart de coût sur 256 jours de validation, avec le planificateur avant correction. Une seule graine, sauf mention contraire.

| Variante | Tous | Léger | Moyen | Dense |
| -- | -- | -- | -- | -- |
| **RL récompensé aussi pour toute la ville, retenu** (deux graines) | −5,3 et −5,1 % | −12,5 % | −11,0 % | +0,5 % |
| RL avec messages, voisins seulement | −4,8 % | −15,5 % | −9,7 % | +2,0 % |
| Le même, qui connaît ses rues et le plan | −2,9 % | −14,8 % | −9,7 % | +5,3 % |
| RL entraîné sur du trafic plus dense | −3,0 % | −12,3 % | −9,6 % | +4,1 % |
| RL qui regarde plus loin, `gamma` 0,997 | −0,9 % | −12,0 % | −6,2 % | +6,4 % |
| RL qui part de l'avis du planificateur | −0,8 % | −14,5 % | −8,0 % | +8,4 % |
| RL qui corrige les prix du planificateur, `tempo-guide` | −3,1 % | −3,6 % | −2,4 % | −3,2 % |
| Planificateur, 3 s de plus par carrefour traversé | −2,9 % | −3,8 % | −3,3 % | −2,4 % |

C'est la récompense partagée avec toute la ville qui aide le plus en trafic dense. La variante entraînée sur du trafic plus dense contenait aussi le plan et les rues.

## Résultat sur une demande habituelle

Mesuré avant la correction du temps de traversée. Temps perdu par trajet, comparé au plan fixe coordonné, sur 20 jours simulés jamais utilisés pour régler les contrôleurs. Une valeur négative est un gain. L'intervalle est à 95 %.

| Trafic | Adaptatif | Max pressure | Planificateur | Jumeau | Jumeau et planificateur |
| -- | -- | -- | -- | -- | -- |
| 50 % | +13 % ± 1 | +30 % ± 2 | −14 % ± 1 | −16 % ± 1 | −15 % ± 1 |
| 75 % | +18 % ± 7 | +51 % ± 14 | −15 % ± 7 | −17 % ± 7 | −15 % ± 7 |
| 100 % | +22 % ± 5 | +55 % ± 8 | −2 % ± 7 | +7 % ± 6 | −1 % ± 10 |

À 50 et 75 %, les trois nouveaux contrôleurs battent le plan fixe et se valent entre eux. **À 100 %, aucun gain n'est démontré.** Sur les 42 jours de réglage, l'assemblage gagnait 6 % en moyenne, mais les 20 jours de test ne le confirment pas. Le jumeau seul y fait moins bien que le plan fixe.

Le planificateur semble surtout utile quand la ville s'écarte de son modèle. Essai sur 10 jours, sans rien régler de nouveau. Les écarts entre les deux colonnes restent dans le bruit à 75 % :

| La vraie ville diffère du jumeau | Trafic | Jumeau | Jumeau et planificateur |
| -- | -- | -- | -- |
| Demande deux fois plus variable d'un jour à l'autre | 50 % | −16 % ± 2 | −15 % ± 3 |
| Demande deux fois plus variable d'un jour à l'autre | 75 % | −10 % ± 9 | −26 % ± 13 |
| Conducteurs plus lents et deux fois plus distraits | 50 % | −14 % ± 1 | −13 % ± 1 |
| Conducteurs plus lents et deux fois plus distraits | 75 % | −11 % ± 10 | −18 % ± 9 |

Les autres mesures, du plan fixe à l'assemblage des deux :

| Trafic | Temps perdu | Essence, l/100 km | Électricité, kWh/100 km | Attente moyenne des piétons | Trajets non terminés |
| -- | -- | -- | -- | -- | -- |
| 50 % | 74 → 63 s | 9,3 → 9,1 | 18,1 → 18,0 | 18 → 13 s | 120 → 111 |
| 75 % | 122 → 104 s | 10,3 → 10,0 | 19,2 → 18,9 | 19 → 14 s | 264 → 226 |
| 100 % | 315 → 311 s | 15,3 → 15,4 | 23,1 → 23,2 | 19 → 16 s | 895 → 924 |

Le gain d'énergie est réel mais petit, 2 à 3 % d'essence.

### Ce qui n'a pas marché

- **Conseil de lever le pied avant un rouge.** Aucun effet mesurable, même avec 50 % de conducteurs équipés. Les rues sont trop courtes, 65 m en médiane avant un feu.
- **Retenir les véhicules à l'entrée du quartier.** Le temps perdu augmente, une fois comptés ceux qui attendent dehors.

### Limites

- Le plan fixe vient d'une méthode classique, calculée avec la demande moyenne exacte. Ce n'est pas le vrai plan de la Métropole.
- Le jumeau et la ville testée partagent le même simulateur, sauf dans l'essai ci-dessus.
- Les parts de virage que connaît le planificateur viennent de comptages simulés sur quatre jours passés.
- L'attente la plus longue des piétons monte de 83 à 90 s, la limite de sécurité.
- La nuit, il faut encore choisir le rouge au repos à la main, avec `lyon6_night.toml`.

## Organisation

| Module | Rôle |
| -- | -- |
| `environment.py` | Seul lien entre `tempo_sim` et `tempo_engine` |
| `scenario.py` | Ville, trafic et réglages, lus dans un fichier TOML |
| `situations.py` | Jours variés, avec leurs habitudes et leurs rues fermées |
| `ppo.py` | Entraînement, un modèle partagé par tous les carrefours |
| `guided.py` | Entraînement de la politique qui corrige le planificateur |
| `assess.py` | Comparaison finale, jour par jour, par type de situation |
| `tune.py` | Réglage des constantes du planificateur, sans apprentissage |
| `evaluate.py` | Comparaison sur le même trafic, avec des graines jamais vues à l'entraînement |
| `optimise.py` | Recherche d'un plan de feux sur le jumeau numérique |
| `streets.py` | Ce que la ville sait de ses rues, pour le planificateur |
| `report.py` | Tableau et rapport HTML d'une comparaison |
| `replay.py` | Enregistrement de deux contrôleurs sur le même trafic |
