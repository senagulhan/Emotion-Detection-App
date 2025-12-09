# Emotion Detection App 🎭

This repository contains the implementation of a **multi-label emotion classification system** based on the GoEmotions dataset and a fine-tuned RoBERTa transformer model. The goal is to detect nuanced emotional expressions from text, supporting multiple co-occurring emotions per input sentence.

## 🚀 Demo

A lightweight and user-friendly web interface is available through **Gradio**, allowing users to input custom English text and receive real-time emotional analysis.

## 🧠 Model

We fine-tuned a **RoBERTa-base** model using the raw version of the [GoEmotions dataset](https://github.com/google-research/googleresearch/tree/master/goemotions). The model is trained to predict 28 emotion labels (excluding neutral), using sigmoid activation and a class-weighted binary cross-entropy loss.

The trained PyTorch model weights are available here:  
➡️ **[Download model.pt](https://drive.google.com/file/d/1F08tU7zTcABNZ1OzlNqTV2EYbYneFexw/view?usp=sharing)**

## 📊 Key Features

- Fine-tuned RoBERTa-base with multi-label support  
- Achieves **Macro ROC-AUC of 0.86** and **Micro ROC-AUC of 0.88**  
- Emotion-wise threshold tuning for better performance on rare classes  
- Real-time predictions using Gradio  
- Handles subtle and compound emotional states  
- Emojis paired with detected emotions for intuitive feedback

## 📝 Usage

### 1. Clone the repository

```bash
git clone https://github.com/yourusername/emotion-detection-app.git
cd emotion-detection-app
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Download model weights

Download the `model.pt` file from [here](https://drive.google.com/file/d/1F08tU7zTcABNZ1OzlNqTV2EYbYneFexw/view?usp=sharing) and place it in the root directory.

### 4. Run the app

```bash
python app.py
```

Or launch the Gradio interface directly via:

```bash
python interface.py
```

## 📁 Project Structure

```
├── EmotionDetectionApp.ipynb       # Jupyter notebook for training & experimentation
├── model.pt                        # Trained model weights (external download)
├── config.py                       # Global configuration and hyperparameters
├── model.py                        # RoBERTa-based classifier definition
├── interface.py                    # Gradio UI wrapper
├── inference.py                    # Prediction pipeline
├── utils.py                        # Data loading, preprocessing, metrics
└── requirements.txt                # Required Python libraries
```

## 📈 Performance

| Emotion        | Precision | Recall | F1-score |
|----------------|-----------|--------|----------|
| Joy            | 0.84      | 0.77   | 0.80     |
| Amusement      | 0.73      | 0.68   | 0.70     |
| Sadness        | 0.71      | 0.60   | 0.65     |
| Anger          | 0.68      | 0.53   | 0.60     |
| Remorse        | 0.42      | 0.31   | 0.36     |
| Embarrassment  | 0.48      | 0.29   | 0.36     |

## 🔬 Technologies Used

- Python 3.10  
- PyTorch & HuggingFace Transformers  
- Gradio  
- Scikit-learn  
- Matplotlib & Seaborn  
- JupyterLab / VS Code  

## 💡 Future Improvements

- Data augmentation for low-frequency emotions  
- Multilingual support via XLM-R or translation pipelines  
- Model interpretability via SHAP or attention visualization  
- Emotion-trigger word highlighting  
- Better UI with interactive visualizations

## 📄 License

This project is for academic and non-commercial use only. All rights reserved © 2025.