### Marine Debris IoU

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

### Marine Debris average precision

| Model | Official test | Central America | Hispaniola | Other places |
|---|---:|---:|---:|---:|
| Random forest, bands | 0.83 | 0.47 | 0.93 | 0.80 |
| Random forest, bands + indices | 0.86 | 0.52 | 0.93 | 0.82 |
| Small head, no encoder | 0.66 | 0.38 | 0.94 | 0.69 |
| U-Net from scratch | 0.51 | 0.58 | 0.88 | 0.56 |
| Frozen encoder + head | 0.60 | 0.70 | 0.93 | 0.60 |
| LoRA, blocks 1-4 | 0.60 | 0.68 | 0.91 | 0.63 |
| LoRA, blocks 5-8 | 0.59 | 0.68 | 0.91 | 0.59 |
| LoRA, blocks 9-12 | 0.67 | 0.67 | 0.92 | 0.58 |
| LoRA, all 12 blocks | 0.59 | 0.67 | 0.93 | 0.61 |
| Full fine-tuning | 0.72 | 0.76 | 0.93 | 0.71 |

### Macro-F1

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

### Differences in Marine Debris IoU on the same scenes

| Comparison | Official test | Central America | Hispaniola | Other places |
|---|---:|---:|---:|---:|
| Frozen encoder + head minus Random forest, bands + indices | -0.25 (-0.36 to -0.10) | +0.29 (-0.01 to +0.46) | +0.05 (-0.07 to +0.14) | -0.19 (-0.42 to -0.01) |
| LoRA, all 12 blocks minus Random forest, bands + indices | -0.24 (-0.35 to -0.10) | +0.35 (+0.05 to +0.49) | +0.05 (-0.08 to +0.16) | -0.18 (-0.42 to -0.01) |
| LoRA, all 12 blocks minus Frozen encoder + head | +0.01 (-0.13 to +0.12) | +0.05 (-0.06 to +0.17) | +0.00 (-0.05 to +0.04) | +0.01 (-0.05 to +0.05) |
| Full fine-tuning minus Frozen encoder + head | +0.09 (+0.01 to +0.14) | +0.14 (+0.02 to +0.26) | -0.01 (-0.07 to +0.03) | +0.10 (+0.01 to +0.16) |
| LoRA, blocks 1-4 minus LoRA, blocks 9-12 | -0.08 (-0.17 to -0.00) | -0.00 (-0.04 to +0.03) | -0.10 (-0.19 to -0.05) | +0.01 (-0.08 to +0.05) |
| LoRA, blocks 5-8 minus LoRA, blocks 9-12 | -0.09 (-0.16 to -0.02) | -0.00 (-0.03 to +0.02) | -0.06 (-0.11 to -0.01) | -0.01 (-0.08 to +0.01) |
| Frozen encoder + head minus Small head, no encoder | -0.01 (-0.25 to +0.25) | +0.22 (+0.03 to +0.42) | +0.10 (+0.01 to +0.23) | -0.12 (-0.36 to +0.05) |

### Mean of the three held-out regions

| Model | Debris IoU | minus forest | minus frozen | Macro-F1 | minus forest | minus frozen |
|---|---:|---:|---:|---:|---:|---:|
| Random forest, bands | 0.45 | -0.01 (-0.10 to +0.08) | -0.06 (-0.14 to +0.07) | 0.55 | -0.04 (-0.07 to -0.01) | -0.21 (-0.26 to -0.16) |
| Random forest, bands + indices | 0.46 |  | -0.05 (-0.14 to +0.09) | 0.59 |  | -0.17 (-0.21 to -0.13) |
| Small head, no encoder | 0.45 | -0.01 (-0.12 to +0.04) | -0.07 (-0.16 to +0.05) | 0.60 | +0.02 (-0.03 to +0.04) | -0.15 (-0.21 to -0.12) |
| U-Net from scratch | 0.43 | -0.03 (-0.13 to +0.03) | -0.08 (-0.15 to +0.01) | 0.64 | +0.05 (+0.01 to +0.08) | -0.11 (-0.15 to -0.08) |
| Frozen encoder + head | 0.51 | +0.05 (-0.09 to +0.14) |  | 0.75 | +0.17 (+0.13 to +0.21) |  |
| LoRA, blocks 1-4 | 0.50 | +0.05 (-0.10 to +0.12) | -0.01 (-0.06 to +0.03) | 0.76 | +0.17 (+0.13 to +0.22) | +0.00 (-0.01 to +0.02) |
| LoRA, blocks 5-8 | 0.51 | +0.05 (-0.09 to +0.13) | +0.00 (-0.04 to +0.03) | 0.78 | +0.19 (+0.15 to +0.24) | +0.03 (+0.01 to +0.04) |
| LoRA, blocks 9-12 | 0.54 | +0.08 (-0.06 to +0.16) | +0.03 (-0.01 to +0.07) | 0.78 | +0.19 (+0.15 to +0.24) | +0.03 (+0.01 to +0.04) |
| LoRA, all 12 blocks | 0.53 | +0.07 (-0.07 to +0.15) | +0.02 (-0.02 to +0.06) | 0.76 | +0.18 (+0.13 to +0.23) | +0.01 (-0.01 to +0.03) |
| Full fine-tuning | 0.59 | +0.13 (-0.01 to +0.20) | +0.08 (+0.02 to +0.12) | 0.79 | +0.20 (+0.15 to +0.26) | +0.03 (+0.01 to +0.06) |

Full fine-tuning minus LoRA, blocks 9-12, debris IoU: +0.050 (+0.011 to +0.073)

LoRA, blocks 9-12 minus LoRA, blocks 1-4, debris IoU: +0.034 (+0.006 to +0.075)

LoRA, blocks 9-12 minus LoRA, blocks 5-8, debris IoU: +0.027 (+0.005 to +0.057)

Without sediment-laden water, iou: full fine-tuning 0.59, forest 0.61 (difference -0.12 to +0.04)

Without sediment-laden water, macro_f1: full fine-tuning 0.77, forest 0.60 (difference +0.12 to +0.23)
