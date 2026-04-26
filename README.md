# 🖼️ AI Image Classifier

A simple web app that uses a pre-trained deep learning model to classify what's in an uploaded image — built with **Streamlit** and **TensorFlow/Keras**.

---

## How It Works

The app uses **MobileNetV2**, a lightweight convolutional neural network pre-trained on [ImageNet](https://www.image-net.org/) (1,000 object categories like cats, dogs, cars, etc.).

When you upload an image:
1. It is resized to 224×224 px and normalized to match the model's expected input
2. MobileNetV2 runs inference and outputs confidence scores across all 1,000 classes
3. The top 3 predictions are displayed with their confidence percentages

---

## Project Structure

```
image-classifier/
├── main.py           # Full app: model loading, preprocessing, UI
├── pyproject.toml    # Project metadata and dependencies (uv)
├── uv.lock           # Locked dependency versions
└── .python-version   # Python version pin
```

---

## Prerequisites

- [Python 3.12+](https://www.python.org/)
- [uv](https://docs.astral.sh/uv/) — fast Python package manager

Install uv if you don't have it:
```bash
pip install uv
```

---

## Setup & Run

```bash
# 1. Clone the repository
git clone https://github.com/wayne-14e/image-classifier.git
cd image-classifier

# 2. Install dependencies (uv creates the virtual environment automatically)
uv sync

# 3. Run the app
uv run python -m streamlit run main.py
```

The app opens in your browser at `http://localhost:8501`.

> **First run:** MobileNetV2 weights (~14 MB) are downloaded automatically by Keras and cached locally. Subsequent runs are instant.

---

## Usage

1. Click **Browse files** and upload a `.jpg` or `.png` image
2. Click **Classify Image**
3. The app shows the top 3 predicted labels with confidence scores

---

## Dependencies

| Package | Purpose |
|---|---|
| `streamlit` | Web UI framework |
| `tensorflow` | MobileNetV2 model & inference |
| `opencv-python` | Image resizing |
| `Pillow` | Opening uploaded image files |
| `numpy` | Array manipulation |

---

## Notes

- The model recognizes **1,000 ImageNet categories** — it works best on common objects (animals, vehicles, everyday items)
- Images outside ImageNet categories (e.g. text documents, abstract art) may produce low-confidence or unexpected results
- No GPU required; the model runs on CPU

---

## License

MIT
