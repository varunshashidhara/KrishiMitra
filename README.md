# KrishiMitra

**An offline crop-disease checker for farmers.** Point a phone or laptop camera at a leaf and KrishiMitra names the crop and the disease, explains why it happens, lists what to do, and reads the answer aloud in 13 languages. The AI model runs on the device itself, so it works with no internet and no server.

- 59 crops and 387 crop-disease classes (diseases, pests, nutrient problems and "healthy")
- Text and voice in English plus 12 Indian languages
- Says "not sure" instead of guessing when confidence is low
- Treatment advice is guidance, not a diagnosis. Always confirm with a local agriculture officer or Krishi Vigyan Kendra before spraying

---

## 1. What is in this repository

There are four separate parts. Most of the work happens in the first one.

| Folder | What it is | Status |
|---|---|---|
| [`offline/`](offline) | **The real app.** A web app that runs the model in the browser (ONNX Runtime Web), plus a Windows launcher and an Android APK project that wraps the same web app | Working |
| [`model/`](model) | Training scripts (Kaggle notebooks), prediction scripts, labels and training results | Working |
| [`server/`](server) | Optional Python live-camera servers that run the PyTorch model on a laptop | Working |
| [`app/`](app) | A native Kotlin / Jetpack Compose Android app | **UI prototype only.** It shows mock results, see section 6 |

Supporting folders:

| Folder | Contents |
|---|---|
| [`models/`](models) | The three exported ONNX models (`india_v1`, `india_v2`, `core`) and `models.json`, which lists their labels and scores |
| [`report/`](report) | Model report, experiment log and dataset card for the core model |
| [`confusion_matrix/`](confusion_matrix) | Confusion matrices for every model (which crops and diseases get mixed up) |
| [`samples/`](samples) | Four field photos for quick tests |

---

## 2. How it works

1. **Training (done once, offline from the app).** A pretrained DINOv2 vision transformer is fine-tuned on public plant-disease datasets in two stages: first only the new classification layer, then the whole network at a low learning rate. The core model uses ViT-S/14, the India models use ViT-B/14. Notebooks are in `model/training/`.
2. **Conversion.** The trained PyTorch model is exported to ONNX and its weights are compressed (4-bit for the India models, 8-bit for the core model) to about 26 to 59 MB. `offline/tools/export_onnx.py` checks that the compressed model gives the same answer as the original on 280 real photos (98.6% to 100% agreement).
3. **On the device.** The page in `offline/web/app.js`:
   - crops and normalises the photo (shorter side resized, centre crop, ImageNet mean and std),
   - runs the ONNX model with WebAssembly and turns the output into probabilities,
   - **picks the crop first** by adding up each crop's class probabilities, then picks the disease **within that crop**,
   - applies the confidence rules described below,
   - looks up the cause, the treatment steps and the translations in `offline/web/data/app.json`,
   - plays pre-recorded voice clips for the chosen language.

### Decision rules in the app

| Situation | What the app does |
|---|---|
| Farmer picked a crop and the photo matches it | Shows the disease among that crop's classes only |
| Farmer picked a crop but the model sees a different one | Asks "Is this *crop*? Yes / No". Yes trusts the farmer, No lets the model guess |
| No crop picked and the model cannot tell two crops apart | Asks which crop it is |
| Best disease probability below 0.28 | Says "not sure" |
| Photo too dark | Asks for a better photo |

The thresholds (`UNSURE`, `CROP_SURE`, `CROP_MARGIN`, `MISMATCH`) are constants at the top of `offline/web/app.js`. The Python live-camera servers use the same rules.

### Other features

- Camera with **auto-capture** when the picture is steady, or upload a photo from the gallery
- **Careful mode**: also checks the mirror image (slower, a little steadier)
- Scan history of the last 20 checks, stored on the device
- Share the answer through WhatsApp, SMS and similar apps
- Urdu is shown right to left
- Optional online extras when there is internet (no keys, no sign-up): a Wikipedia summary, similar photos from Wikimedia Commons, and a Google Lens button. Only the crop and disease names go to Wikipedia. The photo leaves the device only if the user taps the Lens button

---

## 3. Run it

### Windows (the quickest way)

```powershell
cd offline
.\run.bat
```

The first run downloads the voice clips and model files once (a few hundred MB, see section 7). After that it works fully offline at `http://localhost:8777`. `run.bat` starts `serve.ps1`, a small PowerShell web server that sends the cross-origin-isolation headers the multi-threaded model needs. Nothing else has to be installed.

### Android APK

Needs Android Studio or the Android SDK and JDK 17.

```powershell
cd offline\android
Set-Content local.properties "sdk.dir=C\:\\Users\\<you>\\AppData\\Local\\Android\\Sdk"
.\gradlew.bat assembleRelease
```

The build copies `offline/web` into the APK, so the models must already be in `offline/web/models/`. Either run `offline/tools/fetch_assets.ps1`, or build them yourself with `offline/tools/export_onnx.py`. The APK appears in `offline\android\app\build\outputs\apk\release\`. It is signed with the debug key, which is fine for sideloading but not for the Play Store.

The APK is a plain Java `WebView` (`MainActivity.java`). It serves the web files from inside the APK with the same headers as `serve.ps1`, and adds Android-only helpers: share sheet, phone text-to-speech as a fallback voice, Google Lens hand-off and camera and file permissions.

### Python: command line and live-camera servers

Python 3.11 to 3.13. On Linux, install the CPU build of PyTorch first (the command is in `requirements.txt`).

```bash
pip install -r requirements.txt

# Core model: one label out. Downloads its 87 MB weights on first use and checks the SHA-256
python model/predict.py --image samples/tomato_late_blight_1.jpg --top 3

# India model (59 crops): download its 344 MB weights into model/india/ first (see model/india/README.md)
python model/india/predict.py --image leaf.jpg --crop tomato --top 5

# Live camera scan in the browser (laptop camera, or a phone on the same Wi-Fi)
python server/live_camera_india/live_camera_india.py      # http://localhost:8766
python server/live_camera/live_camera.py                  # http://localhost:8765, core model
```

If `model/india/model.pt` is missing, the India server starts in a clearly labelled **mock mode** so you can work on the interface. Mock results are never presented as real.

### Rebuilding the offline assets

```bash
python offline/tools/export_onnx.py          # PyTorch weights -> offline/web/models/*.onnx + models.json
python offline/tools/build_offline_data.py   # translations, causes and advice -> offline/web/data/app.json
python offline/tools/build_audio.py          # voice clips -> offline/web/audio/<lang>/ (hours on a CPU)
```

Extra Python packages for these: `onnx onnxruntime transformers soundfile uroman indic-transliteration`. Details are in `offline/README.md`.

---

## 4. Models and results

| Model | Crops / classes | Size | Test set | Macro-F1 | Accuracy |
|---|---|---|---|---|---|
| Core | 13 / 28 | 26 MB | PlantVillage lab photos (7,520) | 0.995 | 0.995 |
| Core | 13 / 28 | 26 MB | PlantDoc field photos, never trained on (2,806) | 0.714 | 0.743 |
| India v1 (default) | 59 / 387 | 58 MB | Clean test set (27,900) | 0.906 | 0.929 |
| India v1 | 59 / 387 | 58 MB | Real field photos (2,983) | 0.744 | 0.747 |
| India v2 (336 px) | 59 / 387 | 59 MB | Same sets | 0.902 clean, 0.741 field | 0.927 clean |

- On clean photos the right **crop** is found 98.3% of the time. On real field photos it is about 86.5%.
- The best training epoch was chosen using the field or test set, so the scores are slightly optimistic.
- Speed: about 0.2 to 1 s per photo on a laptop, a few seconds on a mid-range phone with India v2.
- Full numbers: `report/` (core model), `model/india/` (India models) and `confusion_matrix/`.

---

## 4b. Charts and confusion matrices

In every confusion matrix a row is the true class and each row sums to 100%. The dark diagonal is right answers, and any colour off it is a mix-up. All matrices live in [`confusion_matrix/`](confusion_matrix).

### India models (59 crops, 387 classes)

The India v2 model names the exact crop and disease for 92.7% of 27,900 clean test photos and the right crop for 98.3%. On real field photos it gets 74.7% exact and 86.6% right crop. India v1 scores about the same (92.9% exact, 98.3% right crop) and stays the default in the apps.

**India v2: which crop does the model see? (clean test photos)**

![India v2 crop confusion matrix](confusion_matrix/india_v2/india_v2_confusion_crops.png)

**India v2: real field photos**

![India v2 crop confusion matrix, field photos](confusion_matrix/india_v2/india_v2_confusion_crops_field.png)

**India v2: all 387 classes**

![India v2 full confusion matrix](confusion_matrix/india_v2/india_v2_confusion_full.png)

**India v1: crops (clean test photos)**

![India v1 crop confusion matrix](confusion_matrix/india_v1/india_v1_confusion_crops.png)

**India v1: real field photos**

![India v1 crop confusion matrix, field photos](confusion_matrix/india_v1/india_v1_confusion_crops_field.png)

**India v1: all 387 classes**

![India v1 full confusion matrix](confusion_matrix/india_v1/india_v1_confusion_full.png)

The most frequent mix-ups are listed in [`india_v2_top_confusions.csv`](confusion_matrix/india_v2/india_v2_top_confusions.csv) and [`india_v1_top_confusions.csv`](confusion_matrix/india_v1/india_v1_top_confusions.csv).

**India v1 training curves**

![India v1 training curves](model/india/training_curves.png)

### Core model (13 crops, 28 classes)

**Field photos (PlantDoc, never trained on)**

![Core model confusion matrix, field photos](confusion_matrix/core_v2/confusion_field.png)

**Lab photos (PlantVillage)**

![Core model confusion matrix, lab photos](confusion_matrix/core_v2/confusion_lab.png)

**Training curves**

![Core model training curves](report/figures/training_curves.png)

**Where the core model goes wrong on field photos**

![Core model field errors](report/figures/field_errors.png)

Hardest classes on field photos: tomato bacterial spot (F1 0.25), tomato mosaic virus (0.49), and tomato and potato early blight (0.51). Small-spot tomato diseases and potato early versus late blight are often confused.

### Sample photos

Four PlantDoc field photos (CC BY 4.0) in [`samples/`](samples) for a quick check:

| Tomato late blight | Potato early blight | Corn common rust | Tomato healthy |
|---|---|---|---|
| ![](samples/tomato_late_blight_1.jpg) | ![](samples/potato_early_blight_1.jpg) | ![](samples/corn_common_rust_1.jpg) | ![](samples/tomato_healthy_1.jpg) |

---

## 5. Data and licences

No training images are stored here. The models were trained on public datasets: PlantVillage, PlantWild, PlantSeg, PlantDoc (used for validation only) and many smaller sources. The full list with licences is in `model/india/README.md` and `report/dataset/README.md`.

Several of these are **non-commercial only** (for example PlantVillage and PlantWild), and the voice clips use Meta's MMS-TTS voices (CC BY-NC 4.0). This project is therefore for education and research, not commercial use.

Open-source components: PyTorch, timm, DINOv2 (Meta AI, Apache-2.0), ONNX Runtime, scikit-learn, pandas, imagehash.

---

## 6. Things to know before you build on it

- **`app/` is a prototype, not a working detector.** `PredictionRepository` reads fixed JSON files from `app/src/main/assets/mock/` through `FakeKrishiMitraApi`, and its history list is hard-coded. The app does download an 87 MB `model.pt`, but nothing runs it yet. It has English strings only. The working product is `offline/`. If you continue `app/`, the natural next step is to load the ONNX models with ONNX Runtime for Android instead of calling a server.
- **The voice clips were generated automatically.** Nobody has listened to them yet. Have native speakers check a few answers in each language.
- **The treatment advice is a draft.** It was written for each disease group in `offline/tools/build_offline_data.py` and `server/live_camera_india/build_advice.py` and has not been reviewed by an agronomist.
- **Where the logic lives.** Almost everything is in `offline/web/app.js` (827 lines). Advice and translations are data (`offline/web/data/app.json`), generated by the scripts in `offline/tools/`, so edit the scripts, not the JSON.
- **Weights are not in git.** `.gitignore` excludes `*.pt`, the voice clips and build output.
- **Kaggle notebooks.** Each `.py` in `model/training/` is the source, and the `.ipynb` next to it is generated with `jupytext --to ipynb`. Before you push a notebook with the Kaggle CLI, replace `YOUR_KAGGLE_USERNAME` in each `kernel-metadata.json` with your own username.
- **Package names.** The Android packages are `com.krishimitra.app` (native prototype) and `com.krishimitra.offline` (APK).

## 7. Known limitations

- About 75% accuracy on real field photos, versus over 99% on clean lab photos
- Similar diseases are mixed up (for example early and late blight). See `confusion_matrix/`
- The model only knows its 59 crops. An unknown plant is forced into the closest known class
- The first run on Windows needs internet to download the voice and model files

---
