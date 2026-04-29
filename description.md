# Cittilenz AI Module: End-to-End Description

> This document is written for a final-year college student with basic AI knowledge. It explains this project from start to finish in simple language.
>
> Important honesty note: this repository contains the **inference code** and the **trained model files**, but it does **not** contain the original dataset, training notebooks, or training scripts. So some parts below are **confirmed from the repo**, and some parts are **careful reconstruction / educated inference**.

---

## 1. One-Minute Summary

This project is a **computer vision API** for detecting civic problems from images.

A user uploads a photo, and the system predicts what issue it sees. The project is designed for city-related use cases like:

- potholes
- road damage
- garbage
- road signs

The system uses **two AI models together**:

1. **YOLO** to detect objects/regions in the image
2. **MobileNetV2** to classify the cropped image region or, if detection fails, the whole image

The project is then exposed through a **FastAPI server**, so another application can send an image and receive a JSON response.

In short:

- **What it does:** classifies civic issues from images
- **Why it exists:** to automate or assist complaint detection / smart-city issue monitoring
- **How it works:** YOLO detection + MobileNet classification + score fusion
- **Where it runs:** locally as a FastAPI app
- **When it was likely built:** model artifacts suggest March 2026; repo packaging happened in April 2026

---

## 2. What Is Definitely Present in the Repo

These are the concrete files in the project:

```text
.
├── ai_server.py
├── mobilenet_model.pth
├── models/
│   └── yolo/
│       └── best.pt
├── requirements.txt
├── README.md
└── description.md
```

### What each file does

- `ai_server.py`
  - main FastAPI app
  - loads both models
  - handles image upload
  - runs prediction logic
  - returns JSON output

- `mobilenet_model.pth`
  - trained PyTorch weights for a MobileNetV2 classifier

- `models/yolo/best.pt`
  - trained Ultralytics YOLO detection checkpoint

- `requirements.txt`
  - Python dependencies for running the API

---

## 3. Confirmed Facts vs Inferred Facts

### Confirmed from code and checkpoints

- The API endpoint is `POST /predict`.
- The MobileNet classifier has **4 classes**:
  - `pothole`
  - `road_damage`
  - `garbage`
  - `road_sign`
- The YOLO detector has **3 classes**:
  - `pothole`
  - `road_damage`
  - `garbage`
- The YOLO checkpoint was trained with:
  - Ultralytics version `8.4.19`
  - image size `640`
  - batch size `16`
  - `30` epochs
  - device `cpu`
  - workers `0`
  - dataset config path `data/yolo/cittilenz.yaml`
  - run name `train3`
- The YOLO checkpoint stores these final validation metrics:
  - precision: `0.69578`
  - recall: `0.61347`
  - mAP@50: `0.68086`
  - mAP@50:95: `0.38185`
- The code combines YOLO confidence and MobileNet confidence like this:
  - `combined = 0.7 * yolo_conf + 0.3 * mobilenet_conf`
  - if both models agree on the class, `+0.2` bonus is added
- If no valid YOLO box is found, the whole image is classified by MobileNet.

### Inferred / reconstructed

- Why `road_sign` exists only in MobileNet and not in YOLO
- Exact dataset size
- Exact annotation tool used
- Exact MobileNet training settings
- Exact train/validation/test split
- Whether MobileNet started from pretrained ImageNet weights or from scratch
- Exact amount of manual work done by the original author

Whenever needed, I clearly mark these as **likely**, **possible**, or **unknown**.

---

## 4. What Problem This Project Is Solving

This project is trying to solve a very practical problem:

> Given an image from a road or public place, identify the civic issue automatically.

Possible real-world uses:

- smart city monitoring
- complaint classification
- municipal dashboard automation
- helping operators sort uploaded citizen photos
- road safety and public infrastructure monitoring

### Why this matters

If a city receives many images from cameras or user complaints, manually checking every image is slow. An AI system like this can:

- reduce manual effort
- help classify issues faster
- prioritize serious problems
- route issues to the right department

---

## 5. High-Level Architecture

```mermaid
flowchart TD
    A["User uploads image"] --> B["FastAPI endpoint: POST /predict"]
    B --> C["PIL loads image in RGB"]
    C --> D["YOLO detects pothole / road_damage / garbage"]
    D --> E{"Any valid box larger than 40x40?"}
    E -- Yes --> F["Crop each box"]
    F --> G["Classify each crop with MobileNetV2"]
    G --> H["Combine YOLO and MobileNet confidence"]
    H --> I["Choose best scoring prediction"]
    E -- No --> J["Classify whole image with MobileNetV2"]
    J --> I
    I --> K["Return JSON response"]
```

### Simple explanation

Think of the system like this:

- **YOLO** answers: "Where is the object and what does it look like?"
- **MobileNet** answers: "What class does this cropped region most likely belong to?"
- The API then mixes both opinions and returns one final label.

---

## 6. End-to-End Flow in Very Simple Steps

When someone sends an image:

1. The API receives the file.
2. The image is opened with Pillow and converted to RGB.
3. YOLO tries to find known object regions.
4. Every detected box is checked.
5. Very small boxes are ignored if width or height is less than `40` pixels.
6. Each remaining box is cropped from the image.
7. That crop is resized to `224 x 224`.
8. The crop is normalized using ImageNet mean and standard deviation.
9. MobileNet predicts the class probabilities.
10. YOLO confidence and MobileNet confidence are combined.
11. If both models agree, the score gets a bonus.
12. The highest-scoring prediction becomes the final answer.
13. If YOLO does not provide a useful box, MobileNet classifies the entire image instead.
14. The API returns:

```json
{
  "issue": "pothole",
  "confidence": 0.72
}
```

---

## 7. Detailed Walkthrough of `ai_server.py`

This section explains the project almost line by line in plain English.

### 7.1 Imports

The code imports:

- `torch`, `torch.nn`
  - deep learning operations
- `torchvision.models`, `torchvision.transforms`
  - MobileNetV2 and image preprocessing
- `ultralytics.YOLO`
  - YOLO detection model
- `FastAPI`, `UploadFile`, `File`
  - API server and file upload handling
- `PIL.Image`
  - image reading
- `cv2`
  - image format conversion and crop handling
- `numpy`
  - array conversion
- `io`
  - byte stream handling

### 7.2 API initialization

The app is created with:

```python
app = FastAPI()
```

This means the project is meant to run as a web API, not as a desktop UI.

### 7.3 YOLO model loading

```python
yolo_model = YOLO("models/yolo/best.pt")
```

This loads the custom trained detection model from disk at startup.

### 7.4 Class list for MobileNet

```python
classes = ['pothole', 'road_damage', 'garbage', 'road_sign']
```

This tells us the MobileNet classifier predicts exactly 4 categories.

### 7.5 MobileNet model creation

The code:

- creates a standard `mobilenet_v2`
- replaces its last classifier layer
- changes the output dimension to `4`
- loads saved weights from `mobilenet_model.pth`

That means the classifier was trained for exactly those 4 labels.

### 7.6 Image preprocessing

Before sending images into MobileNet, the code:

- resizes to `224 x 224`
- converts to tensor
- normalizes using:
  - mean = `[0.485, 0.456, 0.406]`
  - std = `[0.229, 0.224, 0.225]`

These are the standard ImageNet normalization values commonly used with torchvision models.

### 7.7 Prediction logic

The main logic is in `predict_issue(image)`.

#### Step A: run YOLO

YOLO processes the full image and produces:

- bounding boxes
- predicted class IDs
- confidence scores

#### Step B: convert image format

The code converts the PIL image to a NumPy array, then to OpenCV BGR format.

This is done because cropping is easier using NumPy / OpenCV style arrays.

#### Step C: loop through detected boxes

For each box:

- extract coordinates
- get YOLO class name
- get YOLO confidence
- compute width and height
- skip tiny boxes under `40 x 40`

#### Step D: crop and classify

Each valid box is:

- cropped from the image
- converted back to PIL
- transformed for MobileNet
- passed through the classifier

The classifier output is converted into probabilities using `softmax`.

#### Step E: combine both model outputs

The combined score is:

```text
0.7 * YOLO confidence + 0.3 * MobileNet confidence
```

If the YOLO class and MobileNet class match, an extra `0.2` is added.

This means the code gives:

- more importance to YOLO
- some support from MobileNet
- extra reward when both agree

#### Step F: choose only one final prediction

Even if there are multiple detections, the code keeps only the **single best scoring result**.

This is important:

- the API does **not** return all issues in the image
- it returns only **one** issue

#### Step G: fallback if YOLO fails

If no valid box is found:

- the whole image is sent to MobileNet
- the best class from MobileNet becomes the answer

This is a useful fallback design.

---

## 8. Important Hidden Behavior You Should Know

This is one of the most important technical details in the whole project.

### YOLO knows 3 classes, MobileNet knows 4 classes

YOLO classes:

- pothole
- road_damage
- garbage

MobileNet classes:

- pothole
- road_damage
- garbage
- road_sign

### What this means in practice

`road_sign` is **not** one of the YOLO detection classes.

So:

- if YOLO finds a box, the code starts from the YOLO class label
- if MobileNet says `road_sign` for that crop but YOLO says something else, the code still keeps the YOLO class
- therefore, `road_sign` is realistically predicted only in the **fallback whole-image classification path**

### Why this matters

This is a good interview discussion point because it reveals:

- the system is a **hybrid**
- the class spaces are **not perfectly aligned**
- the final result is shaped by implementation logic, not just model quality

### Simple way to explain it in interview

You can say:

> The detector was trained on three issue categories, while the classifier handled four. So road signs appear to be treated more like a classification-only category, probably because the detection dataset did not include reliable road sign bounding boxes.

That is a reasonable, honest explanation.

---

## 9. YOLO Model Details

### 9.1 What YOLO is doing here

YOLO is the **detector**.

A detector does two things:

1. finds where an object is
2. predicts what type of object it is

In this project, YOLO is used to locate civic issues inside the image.

### 9.2 Confirmed YOLO metadata

| Item | Value |
|---|---|
| Framework | Ultralytics YOLO |
| Version | `8.4.19` |
| Checkpoint file | `models/yolo/best.pt` |
| Number of classes | `3` |
| Class names | `pothole`, `road_damage`, `garbage` |
| Likely model family | YOLOv8 nano style architecture |
| Parameters | about `3,011,433` |
| Training date stored in checkpoint | `2026-03-12T12:08:14.656322` |
| Dataset config path | `data/yolo/cittilenz.yaml` |
| Epochs | `30` |
| Batch size | `16` |
| Image size | `640` |
| Device | `cpu` |
| Workers | `0` |
| Run name | `train3` |

### 9.3 Why I say "likely YOLOv8 nano"

The checkpoint YAML shows:

- `depth_multiple: 0.33`
- `width_multiple: 0.25`

Those values match the small/nano-style YOLOv8 architecture pattern.

### 9.4 YOLO validation metrics

Stored in the checkpoint:

| Metric | Value |
|---|---|
| Precision | `0.69578` |
| Recall | `0.61347` |
| mAP@50 | `0.68086` |
| mAP@50:95 | `0.38185` |

### 9.5 What these metrics mean in simple language

- **Precision**
  - when the model predicts an object, how often it is correct

- **Recall**
  - how many real objects it successfully finds

- **mAP@50**
  - a standard detection quality score at IoU threshold 0.50

- **mAP@50:95**
  - a stricter and more complete detection quality score averaged across multiple IoU thresholds

### 9.6 What the metrics suggest

The detector is usable, but not perfect.

A rough interpretation:

- it is reasonably good at spotting the right objects
- it still misses some objects
- localization quality is moderate, not highly precise

For a student project, these numbers are believable and respectable.

### 9.7 YOLO training configuration clues

The checkpoint still stores training arguments such as:

- `pretrained=True`
- `optimizer=auto`
- `lr0=0.01`
- `momentum=0.937`
- `weight_decay=0.0005`
- `close_mosaic=10`
- `mosaic=1.0`
- `fliplr=0.5`
- `translate=0.1`
- `scale=0.5`
- `auto_augment=randaugment`

This strongly suggests the project used mostly standard Ultralytics training defaults with custom data.

### 9.8 Most likely YOLO training command

This exact command is not present in the repo, but based on checkpoint metadata, a very similar command would have been:

```bash
yolo detect train \
  model=yolov8n.pt \
  data=data/yolo/cittilenz.yaml \
  epochs=30 \
  imgsz=640 \
  batch=16 \
  device=cpu \
  workers=0 \
  name=train3
```

This is a reconstruction, not a guaranteed exact command.

---

## 10. MobileNet Model Details

### 10.1 What MobileNet is doing here

MobileNetV2 is the **classifier**.

A classifier does not find objects in the image. It only answers:

> What class does this image or crop belong to?

In this project, MobileNet is used for:

- validating YOLO detections
- giving a second opinion
- classifying the whole image when YOLO fails

### 10.2 Confirmed MobileNet metadata

| Item | Value |
|---|---|
| Framework | PyTorch / torchvision |
| Base architecture | `mobilenet_v2` |
| Output classes | `4` |
| Class names | `pothole`, `road_damage`, `garbage`, `road_sign` |
| Classifier output layer shape | `4 x 1280` |
| Total saved parameters | about `2,263,160` |
| Input size at inference | `224 x 224` |
| Checkpoint file | `mobilenet_model.pth` |

### 10.3 What we can and cannot know

We know:

- the inference architecture
- the class names
- the preprocessing

We do **not** know exactly:

- how many epochs it trained for
- what optimizer was used
- what learning rate was used
- whether it started from pretrained ImageNet weights
- what the final classification accuracy was

### 10.4 Most likely training approach for MobileNet

A typical training pipeline would be:

1. Collect images for all 4 classes.
2. Organize them into class folders.
3. Create train / validation / test splits.
4. Load MobileNetV2.
5. Replace the final classifier layer with 4 outputs.
6. Train using cross-entropy loss.
7. Save the best weights as `mobilenet_model.pth`.

### 10.5 Most likely dataset organization for MobileNet

This exact structure is not in the repo, but a very common setup would be:

```text
data/classification/
├── train/
│   ├── pothole/
│   ├── road_damage/
│   ├── garbage/
│   └── road_sign/
├── val/
│   ├── pothole/
│   ├── road_damage/
│   ├── garbage/
│   └── road_sign/
└── test/
    ├── pothole/
    ├── road_damage/
    ├── garbage/
    └── road_sign/
```

This kind of structure is usually used with `torchvision.datasets.ImageFolder`.

---

## 11. Why Use Two Models Instead of One?

This is a very likely interview question.

### Reason 1: detection and classification are different jobs

- YOLO is good at finding object regions
- MobileNet is lightweight and good at classifying image crops

### Reason 2: second opinion improves robustness

If YOLO predicts something with moderate confidence, MobileNet can support or challenge that result.

### Reason 3: fallback helps when detection fails

If YOLO finds no usable bounding box, MobileNet still gives an answer from the full image.

### Reason 4: modular design

It is easier to improve one model later without rewriting the whole system.

### Tradeoff

Using two models increases complexity:

- more code
- more tuning
- class mismatch issues
- more latency

But for a student project, it is also a clever idea because it demonstrates understanding of model roles.

---

## 12. How the Data Was Probably Organized

Because the dataset is missing, this section is a reconstruction.

### 12.1 YOLO detection dataset

YOLO training metadata points to:

```text
data/yolo/cittilenz.yaml
```

That usually means the dataset probably looked something like:

```text
data/yolo/
├── cittilenz.yaml
├── images/
│   ├── train/
│   └── val/
└── labels/
    ├── train/
    └── val/
```

And the YAML file was probably similar to:

```yaml
train: data/yolo/images/train
val: data/yolo/images/val
nc: 3
names: [pothole, road_damage, garbage]
```

### What YOLO label files usually contain

Each label file is a `.txt` file with lines like:

```text
class_id x_center y_center width height
```

All values are normalized between `0` and `1`.

### Example

```text
0 0.512 0.618 0.231 0.140
```

This would mean:

- class `0`
- object centered at around the middle-right of the image
- with a certain width and height

### 12.2 MobileNet classification dataset

The classification dataset was likely organized by class folders, because that is the simplest and most common PyTorch workflow.

### Likely sources of images

Possible data sources:

- manually collected street images
- Google / public images
- Kaggle / Roboflow / open datasets
- frames extracted from videos
- local photographs

### Likely data preparation steps

- remove blurry or unusable images
- keep class labels consistent
- resize or standardize image input
- avoid too much duplication
- split train and validation data

---

## 13. How This Was Likely Trained End to End

Since you asked for "how I trained this", here is the most realistic reconstruction of the workflow.

Use this as:

- a study guide
- a reproduction guide
- an interview-ready explanation

Do **not** claim every detail as a confirmed historical fact, because the training code is absent.

### Stage 1: decide the target problem

The author likely first decided the problem:

> Detect civic infrastructure issues from road/public-space images.

Then they chose categories:

- pothole
- road damage
- garbage
- road sign

### Stage 2: collect data

The next step would have been image collection.

For this kind of project, they likely gathered:

- pothole images
- broken road / cracked road images
- garbage or waste pile images
- road sign images

At this stage, the quality of the project depends heavily on:

- data variety
- camera angles
- lighting conditions
- urban/rural differences
- image sharpness

### Stage 3: split the problem into two tasks

This project appears to separate the problem into:

1. **object detection task**
   - detect pothole, road damage, garbage

2. **image classification task**
   - classify pothole, road damage, garbage, road sign

This is a smart split because:

- detection is harder but useful for localization
- classification is simpler and useful as a fallback

### Stage 4: annotate the detection dataset

For YOLO, the images would need bounding boxes around the target objects.

Likely annotation tools:

- LabelImg
- CVAT
- Roboflow
- makesense.ai

Each box would be labeled as one of:

- pothole
- road_damage
- garbage

### Stage 5: build the YOLO dataset structure

The author likely created:

- `images/train`
- `images/val`
- `labels/train`
- `labels/val`
- `cittilenz.yaml`

### Stage 6: train YOLO

Based on the checkpoint, YOLO was trained with:

- 30 epochs
- batch size 16
- image size 640
- CPU training
- Ultralytics defaults for many augmentations

The training run name was `train3`, which strongly suggests this was **not the first attempt**. It looks like there were likely earlier experiments such as:

- `train`
- `train2`
- `train3`

That is very normal in student projects.

### Stage 7: evaluate YOLO

The stored validation metrics suggest the author checked the detector performance and kept the best checkpoint as `best.pt`.

### Stage 8: prepare classification data for MobileNet

For MobileNet, the author likely:

- cropped or collected class-specific images
- organized them into folders by class
- made train / validation / test splits

Possible approach:

- use original images directly for classification
- or use cropped object regions from the detection data

### Stage 9: train MobileNetV2

The likely training steps:

1. Load MobileNetV2
2. Replace the last layer with 4 output classes
3. Apply transforms like resize and normalization
4. Train with labeled images
5. Save the trained weights to `mobilenet_model.pth`

### Stage 10: build fusion logic

After both models were available, the author likely asked:

> How do I combine detection and classification?

Their answer was:

- trust YOLO more
- use MobileNet as supporting evidence
- add a bonus when both agree

This led to:

```text
0.7 * YOLO + 0.3 * MobileNet + agreement bonus
```

### Stage 11: add fallback behavior

The author also seems to have realized:

> What if YOLO detects nothing?

So they added a fallback:

- if no valid box is found, classify the full image with MobileNet

That is a practical and sensible design decision.

### Stage 12: wrap it in an API

Finally, the system was packaged in FastAPI so that:

- frontend apps
- mobile apps
- dashboards
- test tools

could easily call the model through HTTP.

---

## 14. How Long This Likely Took

This is one of the things you explicitly asked for.

### What the evidence directly shows

- `mobilenet_model.pth` modified on **March 4, 2026**
- YOLO checkpoint modified on **March 12, 2026**
- YOLO checkpoint metadata date: **2026-03-12T12:08:14.656322**
- `ai_server.py` modified on **March 12, 2026**
- repo was committed on **April 22, 2026**

### What this suggests

At minimum:

- the classifier artifact existed by March 4
- the detector and API integration existed by March 12
- so the project timeline spans at least **8 days**

### Estimated YOLO training time

The YOLO checkpoint stores cumulative epoch timing values ending around:

- `62991.9`

If that value is in seconds, which is the typical interpretation in Ultralytics logs, then training took about:

- `62991.9 / 3600 = 17.5 hours`

Because training was on **CPU**, that long runtime is believable.

### Estimated MobileNet training time

This cannot be known from the repo.

Reasonable estimate:

- on CPU: anywhere from under 1 hour to several hours, depending on dataset size
- on GPU: possibly much faster

### Most realistic overall estimate

For a college-level project like this:

- data collection and cleaning: several hours to multiple days
- labeling detection data: several hours to multiple days
- YOLO training and retries: about a day or more
- MobileNet training and tuning: a few hours to a day
- API integration and testing: a few hours

So a realistic end-to-end effort is likely:

- **a few focused days**
- or **1 to 2 weeks of part-time student work**

That is the safest and most believable answer.

---

## 15. Why the Author Might Have Designed It This Way

Here are likely reasons behind the design choices.

### Why FastAPI?

- simple to build
- fast to prototype
- great for file upload APIs
- auto-generated docs at `/docs`

### Why YOLO?

- strong object detection model
- easy training workflow
- common for student and prototype projects
- good tradeoff between speed and performance

### Why MobileNetV2?

- lightweight
- efficient
- common classification baseline
- easier to deploy than very heavy models

### Why combine them?

- YOLO localizes objects
- MobileNet validates or supplements classification
- fallback improves robustness

### Why only one response label?

Probably because the target application wanted a simple final issue type, not a full structured scene analysis.

---

## 16. Strengths of This Project

- Uses a real deployment format through an API
- Combines two model types, which shows architectural thinking
- Includes fallback behavior
- Uses practical civic issue categories
- Uses standard open-source frameworks
- Easy to integrate with other systems

For a student project, these are meaningful strengths.

---

## 17. Weaknesses and Limitations

This section is very useful for interviews because interviewers like people who understand limitations honestly.

### 17.1 Class mismatch between YOLO and MobileNet

The detector has 3 classes, while the classifier has 4.

That creates logic mismatch.

### 17.2 `road_sign` is not truly integrated into detection

As implemented, `road_sign` is mainly available through fallback classification, not through the detection path.

### 17.3 Only one final issue is returned

If one image contains multiple problems, the API still returns only one label.

### 17.4 No training pipeline included

The repo does not include:

- training scripts
- dataset
- evaluation notebook
- experiment tracking

So reproducibility is weak.

### 17.5 No error handling for production edge cases

The API does not show strong handling for:

- invalid files
- corrupted images
- very large images
- model load failures

### 17.6 No threshold-based rejection

The code always returns a class, even if confidence is not strong enough to trust.

### 17.7 No batch or multi-object output format

A more mature system might return:

- all detections
- bounding box locations
- per-object confidence
- per-class probabilities

This system does not.

---

## 18. How You Can Explain This Project Honestly in an Interview

Since you said this AI model is **not made by you**, this matters a lot.

The best strategy is:

- do not pretend you originally built everything
- do show that you understand it deeply
- explain what is confirmed and what is inferred

### Good honest version

You can say:

> This was not originally my model, but I studied the codebase and reverse-engineered the full pipeline. It is a civic-issue image classification API that combines a YOLO detector with a MobileNetV2 classifier. I understand how the two models interact, what classes they support, what the API does, what the likely training workflow was, and where the implementation has limitations.

That answer is strong, honest, and safe.

### What not to do

Do not confidently invent:

- exact dataset size
- exact MobileNet accuracy
- exact optimizer for MobileNet
- exact number of training epochs for MobileNet

unless you actually find that information elsewhere.

---

## 19. Ready-to-Say 60-Second Interview Answer

If someone asks "Explain your AI project", you can say:

> This project is a FastAPI-based computer vision service for civic issue detection. It takes an uploaded image and predicts the type of issue, such as pothole, road damage, garbage, or road sign. Internally it uses a hybrid approach: a YOLO detector identifies regions of interest for pothole, road damage, and garbage, and then a MobileNetV2 classifier gives a second opinion on the cropped region. If no useful detection is found, the system falls back to classifying the whole image with MobileNet. The final output is a single issue label with confidence. From the available artifacts, I could confirm the YOLO model was trained for 30 epochs at 640 image size with batch size 16 on CPU, and I also analyzed the tradeoffs and limitations of the fusion logic.

---

## 20. Common Interview Questions and Strong Answer Directions

Below are common questions someone may ask based on this project.

### Q1. What problem does this project solve?

**Answer direction:**
It automates civic issue recognition from images so city complaints or monitoring feeds can be categorized faster.

### Q2. Why did you use YOLO?

**Answer direction:**
YOLO is good for object detection because it can both localize and classify objects efficiently.

### Q3. Why did you use MobileNetV2?

**Answer direction:**
MobileNetV2 is lightweight and useful as a fast classifier. In this project it acts as a second opinion and fallback model.

### Q4. What is the difference between detection and classification?

**Answer direction:**
Classification predicts what is in the image. Detection predicts what is in the image and where it is.

### Q5. Why combine two models?

**Answer direction:**
To get localization from YOLO and classification support from MobileNet. This can improve robustness and handle no-detection cases.

### Q6. What classes does the system support?

**Answer direction:**
The final API supports pothole, road damage, garbage, and road sign. But the YOLO detector itself only detects pothole, road damage, and garbage.

### Q7. What is the most important limitation in the current design?

**Answer direction:**
The class mismatch between YOLO and MobileNet. Road sign exists only in the classifier, so it is mainly reachable through fallback classification.

### Q8. What is FastAPI doing here?

**Answer direction:**
It exposes the models as an HTTP API so any frontend or backend can send an image and receive a prediction.

### Q9. What is mAP?

**Answer direction:**
mAP means mean Average Precision. It is a standard object detection metric that summarizes how well the model detects and localizes objects.

### Q10. What do precision and recall mean?

**Answer direction:**
- Precision: among predicted positives, how many were correct
- Recall: among actual positives, how many were found

### Q11. Why is the YOLO image size 640 and MobileNet size 224?

**Answer direction:**
YOLO commonly uses larger images for detection detail, while MobileNet classifiers usually work well with smaller fixed input like 224.

### Q12. How did you likely organize the detection dataset?

**Answer direction:**
In YOLO format with separate `images` and `labels` folders for train and validation, plus a YAML file listing class names and paths.

### Q13. How did you likely organize the classification dataset?

**Answer direction:**
Most likely using class-wise folders such as `train/pothole`, `train/road_damage`, etc., which works well with `ImageFolder`.

### Q14. What happens if YOLO finds nothing?

**Answer direction:**
The code falls back to full-image classification using MobileNet.

### Q15. Why skip boxes smaller than 40 pixels?

**Answer direction:**
Very small crops are often noisy and unreliable for classification. Filtering them helps reduce weak predictions.

### Q16. What metrics do you know for this project?

**Answer direction:**
From the checkpoint metadata, the YOLO model had precision about 69.6%, recall about 61.3%, mAP50 about 68.1%, and mAP50-95 about 38.2%.

### Q17. Why might training have been done on CPU?

**Answer direction:**
Possibly because the project was developed on a machine without GPU access. That is common in student environments.

### Q18. What improvements would you make next?

**Answer direction:**
- align class sets across both models
- return all detections, not one label
- add confidence thresholds
- add proper training scripts
- improve evaluation and reproducibility

### Q19. What would a production version need?

**Answer direction:**
- better error handling
- logging
- monitoring
- model versioning
- dataset versioning
- retraining pipeline
- response format with bounding boxes

### Q20. How would you explain the hybrid scoring formula?

**Answer direction:**
It gives more weight to YOLO because YOLO is the primary detector, adds some influence from MobileNet, and rewards agreement between the models.

---

## 21. Questions an Interviewer Might Ask You Deeply

These are slightly tougher questions.

### Q21. Why not just use YOLO alone?

Possible answer:

> YOLO alone could work, but the author seems to have added MobileNet to increase confidence in cropped objects and to provide a fallback when detection fails. It is a design choice to improve robustness, though it also increases complexity.

### Q22. Why not just use MobileNet alone?

Possible answer:

> MobileNet alone cannot localize the issue in the image. It only gives a class for the full image or crop. YOLO adds localization and object-level understanding.

### Q23. How would you handle multiple issues in one image?

Possible answer:

> I would return a list of detections instead of a single final label, including class name, confidence, and bounding box coordinates.

### Q24. How would you improve road sign support?

Possible answer:

> I would either add `road_sign` to the YOLO detection classes or separate the pipeline cleanly into detection classes and scene classification classes with explicit logic.

### Q25. How would you reduce false positives?

Possible answer:

> I would improve dataset quality, balance classes better, tune confidence thresholds, inspect failure examples, and possibly calibrate the fusion rule.

### Q26. How would you evaluate the MobileNet model?

Possible answer:

> I would use classification metrics like accuracy, precision, recall, F1-score, and confusion matrix on a held-out validation or test set.

### Q27. What is the risk of missing training code?

Possible answer:

> It reduces reproducibility. We cannot exactly recreate the training process, compare experiments, or verify the historical model development choices.

---

## 22. Beginner-Friendly Glossary

### AI model

A trained mathematical system that learns patterns from data and makes predictions.

### Deep learning

A type of machine learning using neural networks with many layers.

### Classification

Predicting what category an image belongs to.

### Detection

Finding both the object type and its location in the image.

### Bounding box

A rectangle around a detected object.

### Epoch

One full pass through the training dataset.

### Batch size

How many images the model processes before updating its weights.

### Confidence score

A number showing how sure the model is about a prediction.

### Pretrained model

A model that was already trained on a large dataset before being adapted to a new task.

### Fine-tuning

Starting from a pretrained model and continuing training on your own dataset.

### Inference

Using a trained model to make predictions on new data.

### API

A software interface that allows other applications to send requests and receive responses.

---

## 23. If You Had to Rebuild This Project Yourself

Here is a practical roadmap.

### Step 1: collect data

- gather images for potholes, road damage, garbage, road signs

### Step 2: prepare two datasets

- one detection dataset for YOLO
- one classification dataset for MobileNet

### Step 3: label detection data

- draw boxes around potholes, road damage, garbage

### Step 4: split train and validation sets

- common split: 80/20 or 70/20/10

### Step 5: train YOLO

- use YOLOv8n or a similar lightweight model

### Step 6: train MobileNetV2

- replace the final layer with 4 classes

### Step 7: evaluate both models

- detection metrics for YOLO
- classification metrics for MobileNet

### Step 8: fuse the models

- combine scores
- add fallback logic

### Step 9: deploy with FastAPI

- create upload endpoint
- return JSON predictions

### Step 10: test with real images

- check both correct cases and failure cases

---

## 24. Best Final Understanding of the Project

If I summarize everything in one paragraph:

This project is a student-style smart-city computer vision API that uses a YOLO detector and a MobileNetV2 classifier together to identify civic issues from uploaded images. The detector handles pothole, road damage, and garbage; the classifier handles those plus road signs. The code crops YOLO detections, classifies them with MobileNet, combines both confidence scores, and returns one best issue label. If detection fails, it classifies the whole image instead. The YOLO checkpoint confirms a 30-epoch CPU training run on a dataset referenced as `data/yolo/cittilenz.yaml`, with moderate but usable validation metrics. The MobileNet architecture is visible, but its exact training history is not stored in the repo. Overall, this is a reasonable hybrid AI deployment project with practical value, clear strengths, and some important limitations around class mismatch, reproducibility, and single-label output.

---

## 25. Final Advice for You

Since this is not originally your AI model, the smartest path is:

1. Understand it thoroughly
2. Speak honestly about what is confirmed
3. Present the architecture and tradeoffs clearly
4. Be ready with improvement ideas

If you do that, you can still discuss the project confidently and intelligently without pretending you built the original training pipeline yourself.
