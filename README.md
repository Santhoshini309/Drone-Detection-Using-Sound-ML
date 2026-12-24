# Drone Sound Detection

## Run (Python 3.10 to 3.12 recommended)
    python -m venv venv
    venv\Scripts\activate            (macOS/Linux: source venv/bin/activate)
    pip install -r requirements.txt
    python train.py                  (needs the dataset, see below)
    python app.py                    then open http://127.0.0.1:5000

## Dataset
Put .wav files in dataset/drone and dataset/no_drone.
Your screenshots' file names (e.g. ...067-bebop...) match the public DroneAudioDataset:
https://github.com/saraalemadi/DroneAudioDataset  (Binary_Drone_Audio: yes_drone -> drone, unknown -> no_drone)
Check that this is the one you used, and cite it.
For a quick first run: python train.py --max-per-class 500 --epochs 5
Scores are written to artifacts/metrics.json.

## What came from your documentation, and what did not
Recovered: app.py (routes, ensemble weights 0.45/0.35/0.20, thresholds 0.5/0.38, SQLite log).
Rebuilt: everything in src/, train.py, templates/index.html (from your screenshots).
Assumed: values marked ASSUMED in src/config.py, and the CNN/MLP layer sizes.

Changed on purpose: the documented app showed the combined score as every model's own score and
always reported 100% agreement. It now shows each model's real score and real agreement.
The final decision is combined with the same weights and thresholds.
