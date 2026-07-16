# CAFE: Collaborative Adaptation without Forgetting in Source-free Domain Adaptation

## Installation

```bash
conda env create -f environment.yml
conda activate sfda
```

## Data

- [Office-Home](https://drive.google.com/file/d/0B81rNlvomiwed0V1YUxQdC1uOTg/view?resourcekey=0-2SNWq0CDAuWOBRRBL7ZZsw)
- [VisDA-C](https://github.com/VisionLearningGroup/taskcv-2017-public/tree/master/classification)
- [DomainNet-126](https://ai.bu.edu/M3SDA/)

Before running the script, set the dataset path in readfile.py. The script converts the dataset into a .txt file that lists the path of every image.

```bash
cd data/office-home
python readfile.py

```

## Source Pretraining

```bash
CUDA_VISIBLE_DEVICES=0 python image_target_of_oh_vs.py --cfg "cfgs/office-home/source.yaml" SETTING.S 0
```

The source pre-trained models can be downloaded from the [tntek/source-free-domain-adaptation](https://github.com/tntek/source-free-domain-adaptation) repository

## Target Adaptation

```bash
CUDA_VISIBLE_DEVICES=0 python image_target_of_oh_vs.py --cfg cfgs/office-home/[cafe/cafe_rn].yaml SETTING.S [0/1/2/3] SETTING.T [0/1/2/3]
```

## Acknowledgement 
This repository is based on the [tntek/source-free-domain-adaptation](https://github.com/tntek/source-free-domain-adaptation) codebase.