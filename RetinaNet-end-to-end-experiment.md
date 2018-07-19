# palm-tree :palm_tree:
[code :palm_tree:](https://github.com/neptune-ml/open-solution-googleai-object-detection/tree/palm-tree)

It took some time but we managed to get a clean detection pipeline ready for experimentation.
It should be relatively easy to iterate through creative ideas and add new architectures/losses and stuff in the process. 

# Dataset
GoogleAI object detection **open-images-v4** dataset. It is large, it is difficult and I think it will stay with us for a little while so it is probably a good idea to get familiar with it.
Check some exploration in [here](https://github.com/neptune-ml/open-solution-googleai-object-detection/tree/master/notebooks/dataset_exploration.ipynb)

# Preprocessing
Nothing fancy here. We are working with a typical pytorch bunch:
* dataset
* dataloader
* * We do preprocess the images with a standard pytorch values:
* * ```python
* * MEAN = [0.485, 0.456, 0.406]
* * STD = [0.229, 0.224, 0.225]
```
* sampler. We are using random sampling of 30000 images per epoch for now. We are planning on introducing hard negative sampling or at least some smarter choice of class distributions.


# Validation
* TF code packed in a user-friendly wrapper
* some results

# Model
### RetinaNet
Model training can be monitored [here](https://app.neptune.ml/-/dashboard/experiment/b15f2f6f-f053-4097-b42c-5bb7f1b5cd1a)



# Pipeline diagram
![pipeline-1](https://gist.githubusercontent.com/jakubczakon/cac72983726a970690ba7c33708e100b/raw/e46d1163e98eb26ea8dc7ff60845c4474643afd0/googleai_detection_solution_1_pipeline.png)
