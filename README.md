# wecis
# IntelliRec: Recyclable Waste Classifier (Intelligence SIG 2026)

>This was my recruitment project for the Web Enthusiasts' Club at NITK regrettably due to a negligence in the submission of the onnx file on my side this was never submitted, Consider this my first project in CV.
The AI usage as stated at the end is according to the policy of the club at the time of recruitment, it goes without saying that i fully understand the written code.


It Classifies 96x96 RGB waste images into 6 classes (cardboard, glass, metal, paper, plastic, trash) with a compact CNN under the limits: ONNX file, at most 350,000 parameters, at most 1.50 MB, at least 75% accuracy on a hidden test set.

## Result
- Submitted: `submission/model.onnx` (from `runs/[E2].onnx`), [245,638] parameters, [0.9x] MB
- Validation accuracy: [100.0]% on 240 images. Stress-test average: [90]% (11 altered copies of the validation images)

## Data
900 training and 240 validation images (96x96 RGB), computer-drawn with one simple template per class. No validation image is a copy of a training image, but nearest-neighbour matching on raw pixels scores 99.6% and the overall colour mix alone scores 100%, so validation is easy and the hidden test may be harder (checks run with help from an AI assistant).

## Model
IntelliRecNet: a 3x3 stride-2 stem, then 9 depthwise-separable blocks (64, 128 and 256 channels) with skip connections and BatchNorm, global average pooling, dropout 0.2 and a linear layer to 6 classes. Total [245,638] parameters. Depthwise-separable blocks and average pooling keep it far below the 350,000 limit.

## Training
PyTorch on a CPU. AdamW (weight decay 0.05), one-cycle learning rate (peak 0.003), label smoothing 0.1, batch size 32, seed 42. The best epoch is exported to ONNX.

## Experiments
| ID | Change | Epochs | Val acc | Stress avg |
|---|---|---|---|---|
| E1 | basic augmentation | 60 | 100.0% | 86.9% |
| E2 | strong augmentation (grayscale, channel swap, hue, noise, blur, hidden patches) | [80] | [ 100.0] | [90.0% ] |

Validation hit 100% by epoch 9, so it could not separate good from better models. I built a stress test by altering the validation images in 11 ways. E1 was weak on noise (60%) and grayscale (67%), which led to E2.

## Reproduce
`py starter_kit/train.py --epochs [80] --aug strong --output runs/E2.onnx`
`py starter_kit/verify_submission.py --model submission/model.onnx --val_dir data/public/val`

## AI assistance
I used Claude (an AI assistant) as a tutor and planner and to help write model.py, train.py and the stress test. I ran all experiments myself on my laptop.
