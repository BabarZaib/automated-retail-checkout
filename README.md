# Automated Retail Product Checkout

**Muhammad Babar Zaib** · MS Computer Science · IBA · Spring 2021

This prototype turns a single photo of a checkout counter into an itemised bill. If a customer puts down two identical packets and one of a different kind, the detector needs to find three items and the receipt needs to show two lines.

I proposed the project and led its technical development for my Data Science Product Development capstone. I wrote the annotation conversion scripts, fine-tuned a YOLOv5l detector, and deployed the checkout API on Azure App Service. I also used Kernel SHAP to investigate what the detector relied on when it recognised a product.

[Training results](#training-and-validation) · [Explainability](#explaining-a-detection) · [Local setup](#run-the-detector-locally) · [API](#checkout-api)

## What I built

| Area | Implementation | Code |
| --- | --- | --- |
| Data preparation | Joined image, category and annotation records with Python and pandas. Converted bounding boxes into normalised YOLO labels. | [Preprocessing notebook](master/PP_YOLOV5.ipynb) |
| Model training | Fine-tuned pretrained YOLOv5l weights in PyTorch on a 6 GB GPU. Tracked losses, precision, recall and mean average precision in TensorBoard. | [Training](master/yolov5/train.py) · [Validation](master/yolov5/test.py) |
| Computer vision | Used OpenCV and NumPy to prepare images, filtered duplicate detections with Torchvision, then counted products and drew labelled boxes. | [Image loader](master/yolov5/utils/datasets.py#L75) · [Detector](master/yolov5/detect.py#L18) |
| Explainable AI | Adapted a Kernel SHAP workflow to follow one detection as different parts of the image were masked. | [SHAP notebook](master/Shap_values_for_ObjectDetection.ipynb) |
| Backend development | Built FastAPI endpoints for image uploads and price updates. Kept product prices separate from model weights so a price change takes effect without retraining. | [Checkout API](master/yolov5/main.py#L37) · [Price list](master/yolov5/price/price.csv) |
| Cloud deployment | Packaged FastAPI and Uvicorn in Docker, published the image to Docker Hub and deployed it on Azure App Service. Integrated Azure Blob Storage for price updates. | [Dockerfile](Dockerfile) · [Storage integration](master/yolov5/main.py#L55) |

## From photograph to bill

```mermaid
flowchart LR
    Photo[Counter photo] --> Model[YOLOv5l]
    Model --> Boxes[Filtered detections]
    Boxes --> Counts[Product counts]
    Boxes --> Image[Annotated photo]
    Counts --> Bill[Itemised bill]
    Prices[Local price list] --> Bill
    Upload[CSV upload] --> Prices
    Upload -.-> Blob[Optional Azure Blob Storage]
```

The image loader preserves the photo’s aspect ratio with padding, converts OpenCV’s BGR channels to RGB and rearranges them for PyTorch. Inference runs with gradients disabled and uses half precision on CUDA.

The detector keeps predictions above 0.40 confidence. Within each product class, it uses non-maximum suppression to remove lower-scoring boxes when their intersection over union (IoU) with a higher-scoring box exceeds 0.50. At checkout, two overlapping boxes might describe the same packet twice or two packets stacked on top of one another. Suppressing the wrong box changes the bill.

With [unit prices of 10 and 4](master/yolov5/price/price.csv), the three packets in the opening example would produce this response from `POST /predict/image`.

```json
{
  "qty":  { "1_puffed_food": 2,  "2_puffed_food": 1 },
  "bill": { "1_puffed_food": 20, "2_puffed_food": 4 }
}
```

Each value in `bill` is the quantity multiplied by the unit price. A failed lookup returns `"price not found"` for that line.

## Training and validation

I started with YOLOv4 in Darknet and moved to YOLOv5 because PyTorch made it easier to experiment with the inference pipeline and connect it to SHAP. To keep training practical on an NVIDIA GeForce RTX 2060 Max-Q, I selected ten puffed food products from the 200 categories in the Retail Product Checkout (RPC) dataset.

I ran into cases where the detector located a product but returned the wrong name. To trace that kind of error, I follow the category ID in the annotation through the model’s class index and label, then check that label against the product name in the price table. A misplaced quote in a label is enough to break the lookup.

### Training configuration

| Setting | Value |
| --- | --- |
| Model | [YOLOv5l](master/yolov5/models/yolov5l.yaml), initialised from pretrained weights |
| Input and batch | 640-pixel input size, 4 images per batch, 30 epochs |
| Optimiser | SGD with Nesterov momentum of 0.937, initial learning rate of 0.01 and weight decay of 0.0005 |
| Training pipeline | Mosaic augmentation, colour jitter, scaling, translation and horizontal flips |
| GPU memory | Automatic mixed precision during training |
| Validation | Exponential moving average of the model weights |

The [training loop](master/yolov5/train.py#L316) evaluates the model after each epoch. The [checkpoint selection rule](master/yolov5/utils/general.py#L919) gives 90% of the weight to mAP across IoU thresholds from 0.50 to 0.95 and 10% to mAP at 0.50.

### Validation results

| Checkpoint | Training loss | Precision | Recall | mAP@0.50 | mAP@0.50–0.95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Epoch 16 · selected** | 0.02467 | 34.01% | 30.56% | **25.47%** | **16.80%** |
| Epoch 30 · final | 0.01405 | 41.94% | 22.15% | 20.89% | 13.70% |

Between epochs 16 and 30, training loss fell while both validation mAP scores declined. I used the earlier checkpoint for the service. The [validation code](master/yolov5/utils/general.py#L270) reports precision and recall at 0.10 confidence, so the table cannot tell us how often the API misses a product at its 0.40 threshold.

## Explaining a detection

A detector can return a different number of boxes each time part of an image is hidden. To use Kernel SHAP, I needed a way to follow the same product across those predictions.

The [explanation notebook](master/Shap_values_for_ObjectDetection.ipynb) selects a reference box, masks patches with the image’s mean colour and runs the detector again. Among predictions of the same class, it selects the box with the greatest overlap with the reference. The score is **detection confidence × IoU with the reference box**. If no matching box remains, the score is zero.

I tried two patch sizes on a 160 × 160 image. Moving from 8 × 8 to 16 × 16 pixels reduced the number of regions from 400 to 100, at the cost of a coarser explanation. To manage memory use, I ran 25 batches of 1,000 samples. The notebook keeps the largest absolute contribution for each patch across batches, preserving its sign. That makes the overlay useful for exploration, but the displayed contributions may no longer sum to the change in score.

In one masking check, the score fell from **0.755 to 0.623** when I hid the top half of the image. The model could have become less confident, moved the box, or done both. I would separate those two effects in a follow-up experiment.

## What I would test next

I would photograph the same set of products in three arrangements, with the packets separated, touching and overlapping. For each arrangement, I would measure the percentage of baskets where **every product count is correct** and record missed and duplicate items separately. That would show whether a change to the suppression threshold actually improves checkout.

## Run the detector locally

The [trained retail model](master/yolov5/weights/best_yolo5l_clothing.pt) is included. The filename comes from the original experiment. You can try inference with your own photo without an Azure account or the RPC training set. The detector recognises ten specific products, so a photo of unrelated groceries may produce an empty result.

This is a 2021 capstone built with Python 3.8 and PyTorch 1.7.1. The public copy keeps that software stack and uses [a separate dependency file](master/yolov5/requirements.txt). Use an isolated environment for local experiments. The service has no authentication and the price endpoint can replace the price list. Keep it on localhost.

From the repository root, activate a Python 3.8 virtual environment and install the dependencies.

```bash
cd master/yolov5
python -m pip install -r requirements.txt
```

Place a photo named `checkout.jpg` in that folder. Open a Python interpreter there and run the following.

```python
from detect import pre_detect

counts = pre_detect(source="checkout.jpg", out="checkout_output")
print(counts)
```

The detector writes the annotated photo to `checkout_output/checkout.jpg`. Running it again with the same filename replaces that output.

## Checkout API

From `master/yolov5`, start the server in the same Python environment.

```bash
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

You can also build and start the container from the **repository root**.

```bash
docker build -t retail-checkout .
docker run --rm -p 127.0.0.1:8000:8000 retail-checkout
```

Open [the interactive API docs](http://127.0.0.1:8000/docs) or send a photo from a second terminal in the folder containing `checkout.jpg`.

```bash
curl -F "file=@checkout.jpg" http://127.0.0.1:8000/predict/image
```

| Endpoint | Upload in the `file` field | Result |
| --- | --- | --- |
| `POST /predict/image` | A JPEG or PNG photo | Product quantities and line amounts in JSON |
| `POST /update_price` | A CSV with unique `Product_name` values and nonnegative integers in `Price` | Replaces the local price list and reports whether the file was copied to Azure |

In this version, each request processes one image in a temporary directory. The detector strips stray apostrophes from the checkpoint labels before matching them to the [price list](master/yolov5/price/price.csv). Each upload replaces the entire price list, so keep all ten rows when changing a single price. Changes inside a disposable container disappear when you remove it.

Azure Blob Storage is optional. To copy price updates to an existing container, supply `AZURE_STORAGE_ACCOUNT`, `AZURE_STORAGE_KEY` and `AZURE_STORAGE_CONTAINER` at runtime through your environment or secret manager. Leave all three unset for local use.

## Working with the notebooks

The public notebooks have their saved outputs cleared. They use project-relative paths and need Jupyter, pandas and SHAP in addition to the detector dependencies. The SHAP example uses the older KernelExplainer interface.

```bash
python -m pip install "jupyterlab<4" "pandas<2.1" "shap==0.39.0"
```

- **Explain a prediction.** Place your photo at `master/yolov5/checkout.jpg` and open the [SHAP notebook](master/Shap_values_for_ObjectDetection.ipynb). Choose a reference detection with `target_index`. Start with a small sample count to check the memory cost.
- **Prepare the data.** Place your own RPC images in `master/train2019/` and `master/val2019/`, with `instances_train2019.json` and `instances_val2019.json` in `master/`. The [preprocessing notebook](master/PP_YOLOV5.ipynb) writes images and labels under `master/images/` and `master/labels/`. Use empty output folders when changing the subset.
- **Fine-tune YOLOv5l.** For a new run, supply compatible pretrained YOLOv5l weights as `master/yolov5/yolov5l.pt`. Run the command below from `master/yolov5`. The [data configuration](master/yolov5/data/rpc.yaml) and [model configuration](master/yolov5/models/yolov5l.yaml) use ten consecutive class indices starting at zero. The original retail checkpoint retains its own label order.

```bash
python train.py --data data/rpc.yaml --cfg models/yolov5l.yaml --hyp data/hyp.finetune.yaml --weights yolov5l.pt --img-size 640 --batch-size 4 --epochs 30
```

The validation figures above come from the original experiment. The cleaned training setup differs in how it indexes the classes, so those scores are historical results.

## Credits

- **Dataset** — Xiu-Shen Wei et al., *RPC: A Large-Scale Retail Product Checkout Dataset*.
- **Detector** — This project adapts [Ultralytics YOLOv5](https://github.com/ultralytics/yolov5). See the [bundled GPLv3 licence](master/yolov5/LICENSE).
- **Interpretability** — The SHAP notebook adapts Steadforce’s *Explainable Object Detection* example.
