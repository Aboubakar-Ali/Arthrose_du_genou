# Classification de la sévérité de l'arthrose du genou par radiographie


## Contexte

L'arthrose du genou est une maladie dégénérative touchant particulièrement les **footballeurs professionnels** (risque x4 à x5). Ce projet automatise la classification de la sévérité radiologique selon l'échelle **Kellgren-Lawrence (KL)** via Deep Learning.

| Grade | Description |
|---|---|
| KL0 | Genou sain |
| KL1 | Arthrose douteuse |
| KL2 | Arthrose minimale |
| KL3 | Arthrose modérée |
| KL4 | Arthrose sévère |

---

## Visualisation des grades KL

*Exemples de radiographies pour chaque grade — de sain (KL0) à sévère (KL4)*

![Exemples par grade KL](Eda_Results/eda_samples_per_class.png)

*Image moyenne par classe — la dégradation progressive de l'espace articulaire est visible*

![Images moyennes](Eda_Results/eda_mean_images.png)

---

## Dataset

**Knee Osteoarthritis Dataset with Severity Grading** — Kaggle (CC BY 4.0) — 8 260 images

![Distribution des classes](Eda_Results/eda_class_distribution.png)

Le déséquilibre est le principal défi : KL4 (3%) vs KL0 (39.6%) — **ratio 13:1**

![Analyse du déséquilibre](Eda_Results/eda_imbalance.png)

---

## Résultats des modèles

| Modèle | Accuracy | F1 Pondéré | F1 KL4 |
|---|---|---|---|
| Baseline CNN | 37.3% | 0.234 | 0.000 |
| **CNN Amélioré** | 37.0% | 0.231 | **0.053** |
| ResNet50 | 38.6% | 0.215 | 0.000 |
| EfficientNetB0 + CLAHE | 38.6% | 0.215 | 0.000 |

![Comparaison des métriques](Eda_Results/comparison_metrics.png)

![Courbes d'apprentissage](Eda_Results/comparison_curves.png)

**Meilleur modèle : CNN Amélioré** — seul à détecter KL4 (F1 = 0.053)

![Matrice de confusion — CNN Amélioré](Eda_Results/cm_cnn_ameliore.png)

---

## Grad-CAM — Interprétabilité

Zones de la radiographie influençant la décision du modèle (vert = correct, rouge = erreur)

![Grad-CAM](Eda_Results/gradcam_analysis.png)

---

## GAN — Données synthétiques KL4

DCGAN entraîné sur 173 images KL4 pour générer des radiographies synthétiques

![Réelles vs Synthétiques](Eda_Results/gan_comparison.png)

![Impact du GAN sur les performances](Eda_Results/gan_impact_comparison.png)

---

## CLAHE — Prétraitement

Contrast Limited Adaptive Histogram Equalization pour rehausser les structures articulaires

![CLAHE vs Original](Eda_Results/clahe_comparison.png)

---

## Structure du projet

```
├── notebook.ipynb                       # Notebook principal (63 cellules)
├── data/                                # Dataset original (train / val / test)
├── data_augmented/                      # Dataset enrichi avec images GAN
├── models/                              # Modeles sauvegardes + historiques JSON
├── Eda_Results/                         # Visualisations et graphiques
└── projet_master_deep_learning.pdf      # Sujet du projet
```

---

## Installation

```bash
conda create -n deep_knee python=3.10
conda activate deep_knee
pip install tensorflow-gpu==2.10.0 numpy pandas matplotlib seaborn scikit-learn pillow opencv-python ipykernel jupyter
conda install cudatoolkit=11.3.1 cudnn=8.2.1 -c defaults
```

Testé sur : Windows 11 — RTX 4070 Laptop — CUDA 12.7 — TF 2.10

---

## Lancer le notebook

1. Selectionner le kernel `Python (deep_knee)` dans VS Code
2. Lancer la **cellule SETUP** (cellule 2) apres chaque restart — tout se charge en ~30s
3. Les modeles se rechargent automatiquement depuis `models/` — pas de reentrainement necessaire

---

## Conclusions

Performances plafonnant a ~38% pour trois raisons structurelles :

1. **Desequilibre 13:1** — KL4 = 3% du dataset, insuffisant pour apprendre
2. **Gap de domaine** — collapse systematique au fine-tuning ImageNet -> radiographies
3. **Subtilite inter-grades** — desaccord radiologue ~20-30% sur KL1/KL2

Les 60%+ publies necessitent : modeles pre-entraines sur donnees medicales (RadImageNet), datasets >10 000 images, regression ordinale.

---

## Licence

Dataset : CC BY 4.0 — Shashwat Work (Kaggle)
