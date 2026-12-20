# Traffic Sign Recognition

<img src="ios/Verkehrszeichen/Assets.xcassets/AppIcon.appiconset/AppIcon.png" width="110" align="right" alt="App icon">

An iPhone app that recognizes German traffic signs live in the camera image. It draws a box around each sign and shows the most recently recognized one in large. Everything runs directly on the iPhone, with no server and no internet connection.

The app can:
- recognize signs live with the camera or in existing videos and photos
- record the drive as a video or photo, including the boxes
- list all recognized signs in a history

https://github.com/user-attachments/assets/6ad1efac-04c0-4805-a0a0-32e57eba5c03

https://github.com/user-attachments/assets/ef8bdab4-6b53-4893-8468-6360a28ef927

## How it works

Two neural networks share the work: YOLO finds where a sign is, and the CNN determines which sign it is.

```mermaid
flowchart LR
    A["Camera image"] --> B["YOLO<br>finds signs"]
    B --> C["Crop<br>64 × 64 px"]
    C --> D["CNN<br>identifies sign"]
    D --> E["Tracking<br>confirms hits"]
    E --> F["Display"]
```

Because the tasks are split, YOLO only needs photos with marked signs. The CNN learns the individual signs mainly from synthetic images, with the same number of images for each of the 43 signs.

| | YOLO (detection) | CNN (classification) |
|---|---|---|
| Model | YOLO26n, pretrained and fine-tuned | built from scratch |
| Size | 2.5 million parameters | 1.2 million parameters |
| Input | full image, 960 × 544 px in the app | crop, 64 × 64 px |
| Output | boxes around all traffic signs | 43 signs + "Other" |
| Training data | 540 street photos (GTSDB) | 21,860 synthetic images (Synset), 824 real signs (GTSDB) |

The CNN consists of four blocks with two convolutional layers each (32, 64, 128 and 256 filters), followed by global average pooling, dropout and softmax. During training, the images are randomly rotated, shifted, zoomed and changed in brightness and contrast.

YOLO also finds signs that the CNN does not know, such as no-stopping signs. The additional class "Other" exists for these cases. Without it, the CNN would have to assign them to one of the 43 signs. With it, most of them are filtered out and not shown.

The number of recognized signs is limited by the GTSDB dataset. GTSDB only marks the 43 signs, so these are the only ones with real photos for training and testing. YOLO was trained only on these 43 signs and treated all other signs in the photos as background. It therefore finds other signs less reliably. Synset contains 211 sign classes, so the CNN could learn more, but a new sign would also need YOLO to be retrained with photos in which that sign is marked.

Tracking follows each sign across several frames. A sign only counts as confirmed once it has been found three times and the CNN is at least 70% certain on average. This prevents flickering and isolated false alarms.

## Results

Measured on 300 street photos with 361 signs that were not used for training (GTSDB test images, same input size as in the app):

| | Value |
|---|---|
| Displayed signs that are correct (precision) | 99.4% |
| Existing signs that are found and correctly identified (recall) | 96.7% |
| CNN alone, on real signs | 361 of 361 correct |
| CNN alone, on 5,465 synthetic test images | 98.1% |
| Speed on the iPhone | 30 recognitions per second |

Some settings were chosen based on these test photos, so the values are rather optimistic.

Accuracy at night, in rain and with reflections in the windshield has not been measured. In portrait mode, signs are recognized later than in landscape mode. The app is a demo, not a driver assistance system.

## Project structure

| Path | Content |
|---|---|
| [model/CNN_training.py](model/CNN_training.py) | Training of the CNN |
| [model/yolo_bb_detection.py](model/yolo_bb_detection.py) | Training of YOLO and evaluation of both networks |
| [model/export_coreml.py](model/export_coreml.py) | Conversion of both networks for the iPhone (Core ML) |
| [ios/](ios/) | App in Swift and SwiftUI |

The trained models are included in the repository, the datasets are not.

## Running the app

You need a Mac with Xcode and an iPhone with iOS 17 or later.

```bash
brew install xcodegen
cd ios
xcodegen
open Verkehrszeichen.xcodeproj
```

Then set your own team in Xcode (see [ios/Signing.xcconfig](ios/Signing.xcconfig)) and run the app on your iPhone.

## Sources and licenses

- [Synset Signset Germany](https://doi.org/10.35097/dcc1znjxu7apx8rn): synthetic images of German traffic signs, Fraunhofer IOSB, CC BY 4.0
- [GTSDB](https://benchmark.ini.rub.de/gtsdb_news.html): German Traffic Sign Detection Benchmark, 900 street photos
- [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/): AGPL-3.0
- Sign graphics in the app: Wikimedia Commons, [individual credits](ios/Verkehrszeichen/Resources/SIGN_IMAGE_CREDITS.md)
