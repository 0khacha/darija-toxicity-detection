# Darija Toxicity Detection 🛡️
A specialized NLP pipeline for detecting toxic content (bad words, insults, hate speech, spam) in **Moroccan Darija** and **Arabizi** using transformer-based models.

This project tackles the unique challenge of "Arabizi" (Arabic chat alphabet latin), where numbers are used as letters (e.g., `3` for `ع`, `7` for `ح`) and informal spelling is common.

## 🌟 Features

- **🤖 Pre-trained Model**: Zero-setup inference using models hosted on [Hugging Face Hub](https://huggingface.co/0khacha/darija-toxicity-classifier).
- **🌍 Multi-Lingual Support**: Robust handling of Darija mixed with Arabic, English, French, and Tamazight.
- **📚 Rich Dataset**: Trained on over **16,000 Darija/Arabizi sentences** covering diverse social contexts.
- **🧹 Advanced Cleaning**: Specialized preprocessing for Arabizi patterns (e.g., `in3al` detection, repetitive characters).
- **⚡ Fast Inference**: GPU-accelerated predictions with granular confidence scores.
- **🎯 High Accuracy**: Fine-tuned specifically on a curated Moroccan Darija dataset.

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/0khacha/darija-toxicity-detection.git
cd darija-toxicity-detection

# Install dependencies
pip install -r requirements.txt
```

### Basic Usage

```python
from src.predict import DarijaPredictor

# Initialize predictor (downloads model from Hugging Face)
predictor = DarijaPredictor()

# Predict toxicity
label, probs = predictor.predict_toxicity("salam khouya")
print(f"Label: {label}")
print(f"Confidence: {probs[label]:.2%}")
```

### Interactive Mode

```bash
python test_pipeline.py
```

### Demo Script

```bash
python run_project.py
```

## 📖 Usage Examples

### Single Prediction

```python
from src.predict import DarijaPredictor

predictor = DarijaPredictor()
label, probs = predictor.predict_toxicity("bghit nakol")

print(f"Prediction: {label}")
print(f"Probabilities: {probs}")
# Output: Prediction: Safe
#         Probabilities: {'Safe': 0.9845, 'Toxic': 0.0155}
```

### Batch Processing

```python
texts = ["salam 3likom", "llah i3tik dl", "llah i3tek sa7a","rak stupid"]

for text in texts:
    label, probs = predictor.predict_toxicity(text)
    print(f"{text} → {label} ({probs[label]:.2%})")
```


## 🤖 Model Details

- **Model ID**: [0khacha/darija-toxicity-classifier](https://huggingface.co/0khacha/darija-toxicity-classifier)
- **Architecture**: Fine-tuned from [SI2M-Lab/DarijaBERT-arabizi](https://huggingface.co/SI2M-Lab/DarijaBERT-arabizi)
- **Training Data**: 16k+ labeled samples (Moroccan Darija, Arabizi, Code-switched text).
- **Task**: Binary Sequence Classification (Safe/Toxic)
- **Framework**: Hugging Face Transformers

### Text Preprocessing

The `DarijaCleaner` applies:
1. **Lowercase conversion**: Standardizes text case
2. **Dash/underscore removal**: `w-a-l-o` → `walo`
3. **Spaced character fixing**: `n 3 a l` → `n3al`
4. **Character elongation**: `heeeey` → `hey`
5. **Whitespace normalization**: Removes extra spaces


## 📊 Performance

The model achieves strong performance on Moroccan Darija toxicity detection:

- **Accuracy**: ~94%
- **F1-Score**: ~93%
- **Inference Speed**: ~50ms per prediction (GPU)

*Note: Actual performance depends on your hardware and dataset.*

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **DarijaBERT Team** at SI2M-Lab for the pre-trained model
- **Hugging Face** for the Transformers library
- **PyTorch** team for the deep learning framework
- The Moroccan NLP community

## 📞 Contact & Support

- **Issues**: [GitHub Issues](https://github.com/0khacha/darija-toxicity-detection/issues)
- **Email**: [mohamedkhacha99@gmail.com](mailto:mohamedkhacha99@gmail.com)
- **Model**: [Hugging Face Model Card](https://huggingface.co/0khacha/darija-toxicity-classifier)

## 🔒 Privacy Note

> [!IMPORTANT]
> The training dataset is **NOT included** in this repository for privacy reasons.
> 
> For research purposes, please contact: [mohamedkhacha99@gmail.com](mailto:mohamedkhacha99@gmail.com)

---

<div align="center">
  <strong><i>Built with ❤️ for the Moroccan NLP community</i></strong>
</div>
