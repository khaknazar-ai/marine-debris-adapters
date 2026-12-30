# Adapting a Sentinel-2 encoder to marine debris: does it hold in a new region?

Marine debris can be mapped in free Sentinel-2 satellite images, but labelled examples are few and come from a handful of places. This project adapts a pre-trained satellite image encoder to the task and asks three questions:

1. With a fixed number of trainable parameters, does it matter **which layers** receive the adapters?
2. Does a gain over a simple baseline survive in a **region the model has never seen**?
3. Do labelled **past observations** of the same place help, and does the prediction really depend on them?

## Main findings

- **The standard test and the average over new regions disagree.** On the official test, a random forest finds debris best among the models of the first part (IoU 0.66 against 0.49 for the fully fine-tuned encoder). Averaged over three unseen regions, the encoder is ahead (0.59 against 0.46), but the interval of the difference still includes zero (-0.01 to +0.20). The lead comes from Central America; in the other places the forest is ahead.
- **Averaged over all classes the encoder is better.** Mean macro-F1 in unseen regions is 0.79 against 0.59 for the forest (difference +0.15 to +0.26). The gain is clear on the official test, in Central America and in the other places; in Hispaniola it is small and uncertain.
- **Position matters a little.** With 73,728 parameters each, adapters in the last four blocks find debris better than adapters in the first or middle four (+0.03 IoU, intervals above zero). Full fine-tuning is better still, by 0.05, with about 300 times as many trainable encoder parameters. Among the held-out regions the effect of position appears only in Hispaniola, and adapters spread over all 12 blocks do about as well as the last four.
- **Past observations of the same place help with debris.** They raise debris IoU of the fine-tuned encoder in both regions with enough data (0.43 to 0.51 and 0.76 to 0.80), more than any control memory does. Macro-F1 over all classes does not change measurably.
- **Follow-up, preliminary: the encoder finds debris better with spectral indices and attention.** With eight indices as a third source of features, weighed by attention in every pixel, mean debris IoU in unseen regions rises from 0.59 to 0.65 (gain +0.02 to +0.10) and on the official test from 0.49 to 0.67 (gain +0.10 to +0.26). Whether attention itself is needed is not shown. Mean macro-F1 does not change measurably; in Central America it falls from 0.82 to 0.79. See [Follow-up](#follow-up-can-the-fine-tuned-encoder-find-more-debris).

## Why a second test protocol?

The official test split of [MARIDA](https://doi.org/10.5281/zenodo.5151941) shares no scene with training, but 327 of its 359 patches lie on Sentinel-2 tiles that also occur in training. It says little about new places. I therefore also hold out one region at a time:

| Held-out region | Tiles | Scenes | Scenes with debris |
|---|---|---:|---:|
| Central America | 16* | 33 | 29 |
| Hispaniola | 18Q*, 19Q* | 16 | 12 |
| Other places (Africa, Asia, Scotland) | all others | 14 | 14 |

Whole scenes stay together. Validation scenes come only from the training regions.

## Results

Mean of three seeds. Brackets show 95% intervals from resampling whole scenes, because pixels of one scene are not independent. Average precision and all pairwise differences are in [results/summary.md](results/summary.md).

**Marine Debris IoU**

| Model | Official test | Central America | Hispaniola | Other places |
|---|---:|---:|---:|---:|
| Random forest, bands | 0.50 (0.39 to 0.62) | 0.09 (0.03 to 0.36) | 0.62 (0.55 to 0.67) | 0.64 (0.43 to 0.76) |
| Random forest, bands + indices | 0.66 (0.57 to 0.75) | 0.11 (0.04 to 0.35) | 0.69 (0.62 to 0.74) | 0.58 (0.27 to 0.82) |
| Small head, no encoder | 0.41 (0.28 to 0.58) | 0.18 (0.12 to 0.28) | 0.65 (0.49 to 0.74) | 0.51 (0.23 to 0.67) |
| U-Net from scratch | 0.39 (0.27 to 0.54) | 0.35 (0.19 to 0.52) | 0.58 (0.42 to 0.68) | 0.36 (0.15 to 0.55) |
| Frozen encoder + head | 0.40 (0.23 to 0.60) | 0.40 (0.18 to 0.60) | 0.74 (0.65 to 0.80) | 0.39 (0.11 to 0.61) |
| LoRA, blocks 1-4 | 0.38 (0.26 to 0.56) | 0.45 (0.23 to 0.63) | 0.65 (0.49 to 0.74) | 0.42 (0.12 to 0.65) |
| LoRA, blocks 5-8 | 0.38 (0.24 to 0.55) | 0.46 (0.22 to 0.63) | 0.68 (0.59 to 0.76) | 0.39 (0.09 to 0.63) |
| LoRA, blocks 9-12 | 0.46 (0.32 to 0.62) | 0.46 (0.24 to 0.63) | 0.75 (0.65 to 0.82) | 0.41 (0.12 to 0.63) |
| LoRA, all 12 blocks | 0.41 (0.29 to 0.60) | 0.45 (0.22 to 0.64) | 0.74 (0.63 to 0.82) | 0.40 (0.10 to 0.63) |
| Full fine-tuning | 0.49 (0.35 to 0.66) | 0.54 (0.31 to 0.69) | 0.73 (0.62 to 0.81) | 0.49 (0.17 to 0.71) |

**Macro-F1 over all classes**

| Model | Official test | Central America | Hispaniola | Other places |
|---|---:|---:|---:|---:|
| Random forest, bands | 0.66 (0.58 to 0.73) | 0.35 (0.28 to 0.41) | 0.71 (0.56 to 0.75) | 0.59 (0.44 to 0.64) |
| Random forest, bands + indices | 0.71 (0.64 to 0.75) | 0.43 (0.35 to 0.51) | 0.72 (0.58 to 0.77) | 0.61 (0.48 to 0.65) |
| Small head, no encoder | 0.75 (0.68 to 0.79) | 0.45 (0.40 to 0.50) | 0.72 (0.53 to 0.76) | 0.65 (0.48 to 0.68) |
| U-Net from scratch | 0.77 (0.70 to 0.80) | 0.61 (0.55 to 0.65) | 0.63 (0.50 to 0.70) | 0.67 (0.51 to 0.72) |
| Frozen encoder + head | 0.85 (0.78 to 0.88) | 0.76 (0.69 to 0.79) | 0.78 (0.67 to 0.87) | 0.72 (0.56 to 0.77) |
| LoRA, blocks 1-4 | 0.83 (0.76 to 0.87) | 0.79 (0.73 to 0.82) | 0.74 (0.63 to 0.85) | 0.73 (0.56 to 0.79) |
| LoRA, blocks 5-8 | 0.84 (0.77 to 0.88) | 0.80 (0.73 to 0.82) | 0.79 (0.67 to 0.89) | 0.75 (0.58 to 0.81) |
| LoRA, blocks 9-12 | 0.85 (0.79 to 0.88) | 0.82 (0.75 to 0.83) | 0.79 (0.67 to 0.89) | 0.74 (0.58 to 0.79) |
| LoRA, all 12 blocks | 0.84 (0.78 to 0.88) | 0.81 (0.74 to 0.83) | 0.77 (0.67 to 0.87) | 0.72 (0.55 to 0.79) |
| Full fine-tuning | 0.87 (0.81 to 0.90) | 0.82 (0.75 to 0.84) | 0.76 (0.66 to 0.86) | 0.78 (0.59 to 0.88) |

Macro-F1 averages the classes that occur in each test set: 11 in the official test and Central America, 9 in the other two.

| Mean of the three held-out regions | Debris IoU | minus forest | Macro-F1 | minus forest |
|---|---:|---:|---:|---:|
| Random forest, bands | 0.45 | -0.01 (-0.10 to +0.08) | 0.55 | -0.04 (-0.07 to -0.01) |
| Random forest, bands + indices | 0.46 |  | 0.59 |  |
| Small head, no encoder | 0.45 | -0.01 (-0.12 to +0.04) | 0.60 | +0.02 (-0.03 to +0.04) |
| U-Net from scratch | 0.43 | -0.03 (-0.13 to +0.03) | 0.64 | +0.05 (+0.01 to +0.08) |
| Frozen encoder + head | 0.51 | +0.05 (-0.09 to +0.14) | 0.75 | +0.17 (+0.13 to +0.21) |
| LoRA, blocks 1-4 | 0.50 | +0.05 (-0.10 to +0.12) | 0.76 | +0.17 (+0.13 to +0.22) |
| LoRA, blocks 5-8 | 0.51 | +0.05 (-0.09 to +0.13) | 0.78 | +0.19 (+0.15 to +0.24) |
| LoRA, blocks 9-12 | 0.54 | +0.08 (-0.06 to +0.16) | 0.78 | +0.19 (+0.15 to +0.24) |
| LoRA, all 12 blocks | 0.53 | +0.07 (-0.07 to +0.15) | 0.76 | +0.18 (+0.13 to +0.23) |
| Full fine-tuning | 0.59 | +0.13 (-0.01 to +0.20) | 0.79 | +0.20 (+0.15 to +0.26) |

On the official split the forest reaches a debris IoU of 0.66. The [MARIDA paper](https://doi.org/10.1371/journal.pone.0262247) reports 0.67 for the same features, so the data are read correctly. The paper's best forest also uses texture features (macro-F1 0.79); I did not compute those.

**What happens in Central America.** In this fold, training contains sediment-laden water from a single scene, while the held-out region is full of it. The forest calls about 10,000 of these pixels debris, most of them in one scene. Without sediment pixels its IoU is 0.46 instead of 0.11, the same as the adapter in blocks 9-12 (0.46) and below full fine-tuning (0.54). The encoder models make almost no such errors. Without sediment pixels the means of the three regions are 0.59 for the encoder and 0.61 for the forest, so the debris advantage of the encoder depends on this one confusion. Its lead in macro-F1 does not (0.77 against 0.60).

## Do past observations help?

For each scene of a held-out region, a memory holds labelled pixels from **earlier** scenes of the same Sentinel-2 tile. The class shares among the nearest memory pixels are mixed with the model's probabilities. The number of neighbours and the mixing weight come from validation scenes in the training regions. The encoder is the fully fine-tuned one, which had the best validation scores. Only scenes with an earlier scene of the same tile are scored (29 in Central America, 12 in Hispaniola), so the numbers differ from the tables above.

| Marine Debris IoU | Central America, fine-tuned encoder | Hispaniola, fine-tuned encoder | Central America, forest | Hispaniola, forest |
|---|---:|---:|---:|---:|
| No retrieval | 0.43 | 0.76 | 0.07 | 0.68 |
| **Earlier scenes of the same place** | 0.51 | 0.80 | 0.25 | 0.79 |
| Control: scenes from other regions | 0.35 | 0.78 | 0.03 | 0.73 |
| Control: random memory pixels | 0.43 | 0.76 | 0.09 | 0.69 |
| Control: shuffled labels | 0.43 | 0.76 | 0.10 | 0.70 |
| Forest retrained with the same scenes | | | 0.19 | 0.83 |

For the fine-tuned encoder the gain is +0.08 (+0.05 to +0.11) in Central America and +0.04 (+0.02 to +0.06) in Hispaniola. Same-place memory also beats each control in both regions, with every interval above zero. Shuffled labels and random pixels give almost no gain, so the labels of similar pixels matter. In Hispaniola, memory from other regions gives about half of the gain, so not all of it is specific to the place. For the forest the gain is clear only in Central America. In Hispaniola, retraining the forest with the same scenes scores highest (0.83 against 0.80 for the encoder with retrieval); I did not retrain the encoder with them. In the third group only five scenes and 49 debris pixels qualify, too few for a conclusion.

## Follow-up: can the fine-tuned encoder find more debris?

These models were designed **after** I had seen the test results above, and several were tried. Read the numbers as preliminary; they need confirmation on scenes that played no part in the design. Each model still chooses its learning rate and checkpoint on validation scenes and is trained with three seeds.

**The attention model.** The indices combine bands into signals known to stand out for floating material. The model gets the eight indices of the forest as a third source next to encoder features and raw bands. In every pixel, attention weighs the three sources and a gate decides how much of the mix is passed on. The mix goes to the head together with the encoder features and the raw bands.

| Marine Debris IoU | Official test | Central America | Hispaniola | Other places | Mean of three regions | minus full fine-tuning |
|---|---:|---:|---:|---:|---:|---:|
| Full fine-tuning | 0.49 | 0.54 | 0.73 | 0.49 | 0.59 |  |
| + indices, plain mixing layer | 0.62 | 0.60 | 0.71 | 0.50 | 0.61 | +0.02 (-0.04 to +0.08) |
| **+ indices, attention over sources** | 0.67 | 0.61 | 0.79 | 0.55 | 0.65 | +0.06 (+0.02 to +0.10) |
| Attention model + Lovasz loss | 0.75 | 0.57 | 0.83 | 0.65 | 0.69 | +0.10 (+0.04 to +0.16) |
| Attention model + 111 MADOS scenes in training | 0.55 | 0.60 | 0.81 | 0.48 | 0.63 | +0.04 (-0.01 to +0.11) |
| Attention model + an expert per water type | 0.66 | 0.67 | 0.79 | 0.48 | 0.65 | +0.06 (+0.02 to +0.11) |

Here the intervals resample scenes and training runs together. [results/followup.md](results/followup.md) lists all twelve follow-up models, also those that did worse, and their differences from the attention model.

- **Is it the attention?** Not shown. The attention model is ahead of a plain mixing layer of about the same size by 0.04, but the interval just includes zero (-0.004 to +0.095).
- **A loss that follows IoU** ([Lovasz](https://arxiv.org/abs/1705.08790)) gives the highest mean over regions. Its gain over the attention model is +0.07 on the official test, with an interval just above zero (+0.004 to +0.15). Over the regions the gain is not proven (-0.01 to +0.09), and in Central America its score is lower.
- **More scenes did not help debris.** [MADOS](https://doi.org/10.5281/zenodo.10664073) contains all 63 MARIDA scenes, so I compared pixels and kept only the 111 scenes that are new (the list is in `mados_new_scenes.txt`; the comparison script is not included). With them, debris is mistaken for ships less often, but water is mistaken for debris more often. Mean macro-F1 over the regions is 0.82 against 0.79, but the interval includes zero and the gain comes from Hispaniola alone. On the official test both debris IoU (0.67 to 0.55) and macro-F1 (0.88 to 0.84) fall. MADOS gives no locations, so some of these scenes may lie in a held-out region.
- **Experts per water type** score higher in Central America (+0.06, interval above zero) and lower in the other places (-0.07, interval just includes zero). The type of water is found from the image alone.
- **Short tests of about 20 changes** (other attention formulas, losses, window sizes, loops, a mixture of experts) used validation scenes only; every run is in `results/screen/`.

## Method

| | |
|---|---|
| Data | MARIDA: 1,381 patches of 256 x 256 pixels, 11 bands, 63 scenes, 837,377 labelled pixels. Four water-related classes are merged into Marine Water, as in the paper |
| Encoder | ViT-S/16 trained with DINO on Sentinel-2 images ([weights](https://huggingface.co/torchgeo/vit_small_patch16_224_sentinel2_all_dino), SSL4EO-S12) |
| Input | 64 x 64 crops enlarged to 224 x 224; the two bands missing in MARIDA are set to zero |
| Head | Small convolutional head on encoder features and raw bands; the same head for every encoder model of the first part. The index models add a third input |
| Adapters | LoRA on the query-key-value layer. Rank 12 in four blocks or rank 4 in all twelve: 73,728 parameters each, against 22.6 million in the encoder |
| Baselines | Random forest on single pixels, the head without encoder, a small U-Net |
| Selection | Three settings per method, chosen by macro-F1 on validation scenes. The test set is never used to choose settings, but the follow-up models were designed after seeing test results. A few interrupted runs were repeated; the last complete run is reported |

## Limits

- Only 3,399 pixels are labelled as debris, so the intervals are wide.
- Labels are sparse. Scores cover annotated pixels, not whole images.
- Class balancing for the neural models was chosen on the official validation scenes; some of them lie in regions that are held out later.
- For five of the eight neural methods the best learning rate was the largest one tried in at least two of the four splits. A wider search might help them and could change the comparison of adapter positions.
- In the first part, intervals reflect the choice of scenes, not the variation between training runs, which can be larger than the differences between adapter positions.
- The region folds differ in training size: only 203 training patches when Central America is held out.

## Run it

```bash
pip install -r requirements.txt    # training and tests need an NVIDIA GPU
python tests/test_core.py          # synthetic data, no download
# put MARIDA.zip and the encoder weights into data/, then:
python data.py
bash run_all.sh                    # GPU_REST=1 halves the GPU load
for s in central_america hispaniola other; do python retrieval.py $s full; done
python report.py

# follow-up: one split and one model at a time; endings such as _lovasz or _watertypes switch on the variants
python train.py central_america --methods full_indices_mix full_indices_attention full_indices_attention_lovasz
python mados.py                    # needs data/mados/MADOS.zip; keeps only the scenes in mados_new_scenes.txt
python train.py central_america --methods full_indices_attention --extra data/mados
python followup.py                 # needs every model listed in followup.py on all four splits; _mados means --extra data/mados
```

`data.py` reads the zip file and builds the splits, `models.py` holds the adapters, `train.py` and `forest.py` run the experiments, `retrieval.py` tests past observations, `metrics.py`, `report.py` and `followup.py` compute scores and tables. For the follow-up, `losses.py` and `watertypes.py` hold the added parts, `screen.py` and `attention.py` the short tests, and `layers.py` looks inside a trained model. The dataset, the encoder weights and the saved predictions (about 700 MB) are not in this repository; the scores of every run are in `results/`.

## Credits

MARIDA by Kikaki et al. (2022), CC BY 4.0. MADOS by Kikaki et al. (2024), CC BY 4.0. Encoder weights by Wang et al. (SSL4EO-S12) through TorchGeo, CC BY 4.0. Spectral index formulas follow the MARIDA authors' code (MIT).

Developed and documented with AI tools.
