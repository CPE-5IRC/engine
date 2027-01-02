# Quels résultats essayer de reproduire ?

## Contrôle rapide sur le simulateur de cette branche

Lancer `uv run --locked python -m tempo_training evaluate --weights models/NOM.pt` depuis `engine/training`. La [liste des fichiers](../README.md#3-changer-de-champion) indique les graines. Les huit poids ont été rejoués sur la même petite métropole, graine 741000031, 300 s de demande, 285 véhicules et 31 piétons. Les valeurs sont arrondies. Une seule ville ne permet pas de classer les méthodes.

| Politique et épisodes | Attente auto (s) | Attente piéton (s) | Max piéton (s) | Coût |
|---|---:|---:|---:|---:|
| Réactif | 33,32 | 9,13 | 52 | 44 661 |
| PPO + GAT ×4 aval, 800 | 29,29 | 10,94 | 47 | 42 193 |
| PPO + GAT ×2, 672 | 31,76 | 12,03 | 55 | 43 999 |
| PPO + GAT ×2 aval, 480 | 27,57 | 10,71 | 46 | 41 111 |
| PPO + GAT ×4, 480 | 30,46 | 6,87 | 36 | 42 710 |
| PPO local ×4, 800 | 33,96 | 10,71 | 50 | 45 095 |
| PPO + GAT progressif, 576 | 29,24 | 14,58 | 56 | 42 781 |
| PPO + GAT historique, 576 | 35,03 | 6,10 | 43 | 45 723 |
| PPO local historique, 384 | 35,05 | 8,16 | 50 | 45 018 |

Le coût est l’opposé du retour commun. Il cumule le temps passé dans le système et un supplément progressif lié à l’attente cumulée. Une auto roulant à 5 km/h ou moins est comptée en attente. Les moyennes auto et piéton divisent chacune les secondes d’attente par la demande de leur groupe. Une somme de ces moyennes donnerait le même poids aux deux groupes, indépendamment de leurs effectifs.

## Campagne de décembre 2026 avant correction des voies internes

Cinq variantes × 24 graines, puis huit entraînements ×2 avec pénalité aval. Les 128 entraînements de 800 épisodes représentent 102 400 épisodes, démonstrations comprises. Les graines modifient l’initialisation, l’ordre des lots et le guidage. Les villes d’apprentissage restent communes.

Sélection parmi les sauvegardes de 96 à 768 par pas de 96 et celle à 800. Sur les six villes de validation, privilégier les plus faibles dépassements piétons, puis l’attente auto. Sur le premier test de 45 scénarios, il faut réduire coût et attente auto, garder le P99 piéton à 60 s au plus et le maximum à 80 s au plus.

- **Répétabilité.** PPO + GAT ×2 réussit pour 19 graines sur 24, contre 18 sur 24 pour ×4 aval. Chaque variante compte 23 graines valides. Sur ces graines, les écarts moyens auto et coût face au réactif sont de −9,47 % et −6,15 % pour ×2, −8,83 % et −5,76 % pour ×4 aval.
- **Choix des poids fournis.** Parmi les graines respectant les bornes piétonnes sur ce premier test, le fichier retenu pour chaque variante récente minimise le coût. Ce choix exploite le test et favorise les meilleurs cas. Pour estimer la généralisation, examiner les autres villes et plusieurs graines.
- **Généralisation.** Sur 15 villes supplémentaires à trois charges, ×4 aval, graine 208101, réduit l’attente auto de 62,71 à 53,42 s, le coût de 9,38 % et le CO₂ simulé de 5,03 %. L’attente piétonne passe de 6,68 à 10,43 s, avec P99 de 54 s et maximum de 84 s. La borne de 80 s est dépassée. Sur huit graines appariées, ×2 et ×2 aval réduisent l’attente auto de 8,34 % et 7,46 %. Aucune des huit graines de chaque variante ne respecte tous les critères.
- **Autres pistes.** Les précédentes campagnes ont testé le partage du coût entre carrefour, voisins et ville, les observations par voie, les contraintes de Lagrange et l’imitation de Max-Pressure. Les compromis changent selon le trafic et les priorités piétonnes. Les deux poids historiques servent de témoins sur le moteur actuel.

## Après correction des voies internes

Des changements de voie au milieu d’un carrefour pouvaient empêcher son dégagement. Le verrouillage des voies internes a permis de terminer six cas précédemment invalides. Le problème de saturation n’est pas résolu pour autant.

Sur la grande journée à 155 feux, 5 158 autos et 2 411 piétons, ×4 aval réduit l’attente auto de 89,70 à 68,09 s. L’attente piétonne passe de 6,02 à 19,01 s. En surcharge, 1 015 voitures ne terminent pas avec ce modèle, contre zéro pour le réactif. Deux intersections peuvent se bloquer mutuellement. Un tel essai ne doit pas servir à annoncer un gain moyen.

Ces chiffres historiques ne sont pas des cibles de tests unitaires. Les poids permettent de rejouer les politiques sur la version actuelle. Pour comparer à une autre simulation, commencer par un carrefour commun, des départs identiques, les mêmes boucles et la même définition du temps d’attente. Mesurer aussi les trajets non terminés. La validation sur des quartiers réels de Lyon reste à faire.
