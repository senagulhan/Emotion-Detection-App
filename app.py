import gradio as gr
from inference import EmotionClassifier
from config import Config

classifier = EmotionClassifier()

emoji_dict = {
    "admiration": "👏", "amusement": "😄", "anger": "😠", "annoyance": "😒", 
    "approval": "👍", "caring": "🤗", "confusion": "😕", "curiosity": "🤔", 
    "desire": "😍", "disappointment": "😞", "disapproval": "👎", "disgust": "🤮", 
    "embarrassment": "😳", "excitement": "🤩", "fear": "😨", "gratitude": "🙏", 
    "grief": "😭", "joy": "😊", "love": "❤️", "nervousness": "😬", 
    "optimism": "🌞", "pride": "🏅", "realization": "💡", "relief": "😌", 
    "remorse": "😔", "sadness": "😢", "surprise": "😲", "neutral": "😐"
}

def predict_emotions(text):
    results = classifier.predict(text)
    
    if not results:
        return "<div style='font-size: 18px; color: #555;'>No strong emotions detected</div>"
    
    html_output = "<div style='font-size: 20px; line-height: 1.6;'><h3>Detected Emotions:</h3>"
    for result in results:
        emoji = emoji_dict.get(result['emotion'], "❓")
        html_output += (
            f"<div style='border: 1px solid #ddd; padding: 12px; margin-bottom: 8px; border-radius: 10px; background-color: #f9f9f9; display: flex; align-items: center;'>"+
            f"<span style='font-size: 24px; margin-right: 10px;'>{emoji}</span> "+
            f"<b style='color: #333;'>{result['emotion'].capitalize()}</b>: "+
            f"<span style='color: #007bff; font-weight: bold;'>{result['score']*100:.1f}%</span>"+
            f"</div>"
        )
    html_output += "</div>"
    
    return html_output

def create_interface():
    return gr.Interface(
        fn=predict_emotions,
        inputs=gr.Textbox(lines=3, placeholder="Enter your text here...", label="Your Text"),
        outputs=gr.HTML(label="Predicted Emotions"),
        title="Emotion Detection App",
        description="Detect emotions in text using a fine-tuned RoBERTa model on the GoEmotions dataset. "
                    "Enter any text below to see the predicted emotions and their confidence scores.",
        examples=[
            ["I'm so happy today! This is the best day ever."],
            ["This is incredibly frustrating and annoying, I can't believe it."],
            ["I feel so loved and cared for by my friends and family."],
            ["That sudden noise scared me to death, my heart is still pounding."],
            ["I am just sitting here, thinking about nothing in particular..."]
        ]
    )

if __name__ == "__main__":
    app = create_interface()
    app.launch()