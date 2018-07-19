# palm-tree :palm_tree:
[code :palm_tree:](https://github.com/neptune-ml/open-solution-googleai-object-detection/tree/palm-tree)

It took some time but we managed to get a clean detection pipeline ready for experimentation.
It should be relatively easy to iterate through creative ideas and add new architectures/losses and stuff in the process. 

# Dataset
GoogleAI object detection **open-images-v4** dataset. It is large, it is difficult and I think it will stay with us for a little while so it is probably a good idea to get familiar with it.
Check some exploration in [here](https://github.com/neptune-ml/open-solution-googleai-object-detection/tree/master/notebooks/dataset_exploration.ipynb)

# Preprocessing
Nothing fancy here. We are working with a typical pytorch bunch:
* Dataset
* Dataloader
  * We preprocess the images with standard pytorch values for pretrained models:

   ```python
   MEAN = [0.485, 0.456, 0.406] 
   STD = [0.229, 0.224, 0.225]
   ```
  * no augmentation as of now but since the dataset is huge I doubt we'd need it

* Sampler 
   * We are using random sampling of 30000 images per epoch for now. We are planning on introducing hard negative sampling or at least some smarter choice of class distributions.


# Validation
* It took a while but we managed to wrap competition metric calculation from `tensorflow/models/research/object_detection` in a nice and easy to use function. If you are interested in this part just go to the `src/utils.py`
* We use the `valid_ids` provided by organizers but we added a little twist where we can choose which object classes we want to train/evaluate on. Good for debugging and lets you check if the network is learning anything.

# Model
### RetinaNet
* We took the implementation from https://github.com/kuangliu/pytorch-retinanet
* Having read the [paper](https://arxiv.org/abs/1708.02002) we realized there is some stuff missing so:
** we added initialization explained in there
** we added a functionality that lets you switch easily between different resnet versions (34, 50, 101, 152)
* We made the non max suppression parallel to make sure that we can submit our solution before christmass

**Note**
It took us a while to realize that batchnorm2d needs to be in eval mode during training. It wasn't training with it on. Potentially freezing the entire resnet backbone for an epoch and then unfreezing it (and batchnorm2d too) could be the way to go.

You can check the model training on [neptune.ml](https://app.neptune.ml/-/dashboard/experiment/b15f2f6f-f053-4097-b42c-5bb7f1b5cd1a)
![solution-1_training](https://gist.githubusercontent.com/jakubczakon/cac72983726a970690ba7c33708e100b/raw/ecb9c8612e2d090eb7c579440689858e1d98f192/googleai_neptune_training.png)


# Pipeline diagram
We are passing img_ids via `input` and annotations via `metadata`. 
Then we need to encode labels to `int` and pass that to `loader` and `decoder`.
Loader does all the dataset/loader/sampler logic and passes batches of tensors to `retinanet` model where the magic happens. Output needs to be decoded in `decoder` (duh) where non mas suppression is performed. After that it all goes to `submission_producer` that does the prediction formatting so that we could submit our solution.

![pipeline-1](https://gist.githubusercontent.com/jakubczakon/cac72983726a970690ba7c33708e100b/raw/e46d1163e98eb26ea8dc7ff60845c4474643afd0/googleai_detection_solution_1_pipeline.png)
