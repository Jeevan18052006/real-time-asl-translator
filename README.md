# Real-Time ASL (Sign Language) to Speech Translator

This project is now organized as one complete workflow:

- collect ASL images from your webcam
- convert them into MediaPipe hand-landmark features
- train a classifier model
- run a Flask web app that serves the frontend and predicts signs in real time

## Project structure

- `asl-translator-backend/app.py`: Flask server and model inference
- `asl-translator-backend/predict.py`: optional desktop OpenCV mode with speech
- `asl-translator-fronted/`: browser UI
- `training/collect_images.py`: webcam image collection
- `training/create_dataset.py`: dataset builder
- `training/train_classifier.py`: model trainer
- `dataset.py`: root wrapper for dataset creation
- `train_model.py`: root wrapper for model training
- `run_web.ps1`: quick PowerShell launcher for the web app

## Initial setup

Run these commands from the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

If `python` is not recognized on your machine, install Python first or use the full path to your Python executable.

## Run the web app

```powershell
.\.venv\Scripts\activate
.\run_web.ps1
```

Then open [http://localhost:5000](http://localhost:5000).

You can also start it manually:

```powershell
.\.venv\Scripts\activate
cd "asl-translator-backend"
python app.py
```

## Run the desktop webcam mode

```powershell
.\.venv\Scripts\activate
cd "asl-translator-backend"
python predict.py
```

Press `Esc` to close the OpenCV window.

## Retrain the model with your own data

### 1. Collect images

```powershell
.\.venv\Scripts\activate
python training\collect_images.py --data-dir data --samples 100 --camera 0
```

- Press `Space` to save a frame.
- Press `N` to skip to the next label.
- Press `Esc` to stop.

### 2. Build the landmark dataset

```powershell
.\.venv\Scripts\activate
python training\create_dataset.py --data-dir data --output asl-translator-backend\data.pickle
```

You can also use the root wrapper:

```powershell
.\.venv\Scripts\activate
python dataset.py --data-dir data --output asl-translator-backend\data.pickle
```

### 3. Train the classifier

```powershell
.\.venv\Scripts\activate
python training\train_classifier.py --dataset asl-translator-backend\data.pickle --output asl-translator-backend\model.p
```

Or with the root wrapper:

```powershell
.\.venv\Scripts\activate
python train_model.py --dataset asl-translator-backend\data.pickle --output asl-translator-backend\model.p
```

## Expected files for runtime

The web app expects these files inside `asl-translator-backend/`:

- `model.p`
- `data.pickle`

They already exist in this project, so the app should run without retraining first.

## Troubleshooting

- If the webcam does not open, change the camera index in the command line, for example `--camera 1`.
- If no hand is detected, improve lighting and keep one hand clearly inside the frame.
- If `pip install` fails, make sure Python and `pip` are installed correctly before creating the virtual environment.
