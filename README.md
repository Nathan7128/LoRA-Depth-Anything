# LoRA-Depth-Anything

> Fine-tuning du modèle **Depth Anything V2** avec **LoRA** pour estimer la profondeur métrique d'images de pneumatiques Michelin.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.9-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/🤗%20Transformers-4.57-FFD21E?style=flat)
![PEFT](https://img.shields.io/badge/PEFT-LoRA-6E56CF?style=flat)

Projet réalisé dans le cadre du cours *Transformers* (5e année, Polytech Clermont) par Elina Blanchet, Lola Marie et Nathan Talbot.

## Objectif

Spécialiser un modèle de fondation de vision, [Depth-Anything-V2-Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf), pour prédire des **cartes de profondeur métrique** sur un jeu de données de pneumatiques, tout en respectant une contrainte forte de mémoire GPU. On utilise pour cela le *Parameter-Efficient Fine-Tuning* (PEFT) avec la méthode **LoRA** (Low-Rank Adaptation).

## Résultats (jeu de test)

| Métrique | Valeur |
|---|---|
| δ < 1.25 (δ1) | **97,9 %** |
| δ < 1.25² (δ2) | 99,8 % |
| AbsRel | 0,047 |
| RMSE | 0,14 m |

## Démarche

1. **Prétraitement** (`DepthDataset`) : extraction du canal de profondeur des fichiers `.npy`, conversion automatique millimètres → mètres, masquage des valeurs manquantes et redimensionnement en 518×518.
2. **LoRA** : adaptateurs sur tous les modules linéaires du Transformer (`query`, `key`, `value`, `fc1`, `fc2`), rang 64 et alpha 128, soit 5,3 M de paramètres entraînables (~17,6 % du réseau).
3. **Fonction de coût** (`DepthTrainer`) : combinaison de la *Scale-Invariant Log Loss* (×10) et de la perte L1 (×0,1), avec une activation ReLU en sortie pour des distances positives.
4. **Entraînement** : batch de 2 avec accumulation de gradient sur 8 pas (batch effectif de 16), précision mixte FP16, scheduler cosinus, 30 époques.
5. **Évaluation** : métriques δ1/δ2/δ3, AbsRel et RMSE, courbes d'apprentissage et comparaison visuelle image / vérité terrain / prédiction.

## Contenu du dépôt

| Fichier | Rôle |
|---|---|
| `lora_depth_anything.ipynb` | Notebook complet : données, modèle, entraînement, évaluation |
| `rapport.docx` | Rapport détaillé des choix et de l'analyse des résultats |
| `Doc/` | Sujet du projet |
| `requirements.txt` | Dépendances (PyTorch CUDA 12.6) |

## Lancer le projet

```bash
pip install -r requirements.txt
jupyter notebook lora_depth_anything.ipynb
```

Le notebook attend un dossier `DATASET_DEVOIR/` contenant `images/` et `depth/` (non fourni dans le dépôt). Un GPU compatible CUDA est recommandé.
