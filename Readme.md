# 🍃 Mango Leaf Disease Classification

This project detects **8 types of mango leaf diseases** using Deep Learning (CNN) and provides a **Streamlit web app** for testing new images.

## 📂 Project Structure
mango-leaf-disease/
│── data/ # Dataset (local only)
│── models/ # Trained model
│── src/ # Training + utils
│── app.py # Streamlit app
│── .github/workflows/ # GitHub Actions pipeline
│── requirements.txt
│── README.md

## ⚙️ Setup

1. Install Python 3.7+
2. Install dependencies:
	 ```bash
	 pip install -r requirements.txt
	 ```

## 🏋️‍♂️ Training

Train the CNN model using your dataset:
```bash
python src/train_model.py
```
The trained model will be saved in the `models/` folder.

## 📊 Evaluation

Evaluate the model and print accuracy and confusion matrix:
```bash
python src/evaluate_model.py
```

## 🔍 Inference

Predict disease from a new mango leaf image:
```bash
python src/infer.py path/to/image.jpg
```

## 📝 Notes

- Ensure your dataset is organized as:
	```
	datasets/
		Anthracnose/
		Bacterial Canker/
		...
		Healthy/
	```
- You can add more disease classes by creating new folders in `datasets/`.

## 📦 Requirements

- tensorflow
- numpy
- pandas
- matplotlib
- scikit-learn
- streamlit