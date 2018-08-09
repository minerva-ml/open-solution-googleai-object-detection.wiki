# Cactus :cactus:
[code :cactus:](https://github.com/neptune-ml/open-solution-googleai-object-detection/tree/cactus)

## Experiments
All our experiments are available here: [Experiments :rocket:](https://app.neptune.ml/neptune-ml/Google-AI-Object-Detection-Challenge)

## Introduction
It took us quite a lot of time to develop reasonable solution to this competition.

We have decided to work with **RetinaNet** and focal loss, described in this paper: [Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002). If you are new to RetinaNet - I recommend to skim through blog post that describes [The intuition behind RetinaNet](https://medium.com/@14prakash/the-intuition-behind-retinanet-eb636755607d).

## Dataset
GoogleAI object detection **open-images-v4** dataset. It is large, it is difficult and I think it will stay with us for a little while so it is probably a good idea to get familiar with it.
Check some exploration in [here](https://github.com/neptune-ml/open-solution-googleai-object-detection/tree/master/notebooks/dataset_exploration.ipynb)

## Code
What you can see on [master branch](https://github.com/neptune-ml/open-solution-googleai-object-detection) is training procedure on 10 classes -&gt; you can extend it to work on the entire dataset. We worked with this code to quickly iterate over various ideas.

## Our analysis of the problem
We quickly decided that this competition consist of two subproblems, each to be approached separately:

- *First subproblem* is classes related to *people* and *clothing*, because the bboxes overlap a lot and there are multiple bboxes per image. Here, we have approximately 80 classes.
- *Second subproblem* is remaining classes. Here, we take all these classes and divide it into 7 bins. Each bin is occupied by classes with similar frequency in the dataset. We need such bins to prepare proper epoch as described below. 

## Preprocessing for training
* When we run training for the remaining classes, we make sure that each class (within an epoch) has similar number of occurrences -&gt; we implemented sampler to do this work. Thanks to this we have more balanced problem. In practice we oversample rare classes and subsample frequent classes. 7 bins mentioned above are utilized here.
* Next, we calculate **aspect ratio** and we prepare batches only for images with similar **aspect ratio**. We need this in the next step - resize. After resize all images are similarly squeezed - training signal is better balanced.
* At this point we are ready to feed batch to the network. Images are with similar aspect ratio, classes within the epoch are balanced, so training signal is stronger.
* Resulting experiment is like [this one](https://app.neptune.ml/-/dashboard/experiment/f945da64-6dd3-459b-94c5-58bc6a83f590).

## Other remarks
- It is good to start experimenting with few classes (like 10) and get better feel of the problem. We also run [training on 10 classes](https://app.neptune.ml/-/dashboard/experiment/c779468e-d3f7-44b8-a3a4-43a012315708).
- We noticed, that for rare classes augmentations are necessary :)

## Open Questions
* What to do with highly overlapping bboxes (*people* and *clothing* subproblem).
