"""
Darija Toxicity Detection - Prediction Module

This module provides the DarijaPredictor class for detecting toxic content
in Moroccan Darija and Arabizi text using pre-trained models from Hugging Face.
"""

import os
from typing import Dict, Tuple, Optional
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Import DarijaCleaner
try:
    from src.cleaner import DarijaCleaner
except ImportError:
    from cleaner import DarijaCleaner


class DarijaPredictor:
    """
    Predictor for Darija/Arabizi toxicity detection using Hugging Face models.
    
    This class loads a pre-trained transformer model from Hugging Face Hub
    and provides methods to classify text as Safe or Toxic with confidence scores.
    
    Attributes:
        device (torch.device): The device (CPU/GPU) used for inference
        tokenizer: Hugging Face tokenizer for text preprocessing
        model: Pre-trained sequence classification model
        id_to_label (Dict[int, str]): Mapping from class IDs to labels
    
    Example:
        >>> predictor = DarijaPredictor()
        >>> label, probs = predictor.predict_toxicity("salam khouya")
        >>> print(f"Label: {label}, Confidence: {probs[label]:.2%}")
        Label: Safe, Confidence: 98.50%
    """
    
    def __init__(self, model_name: str = '0khacha/darija-toxicity-classifier') -> None:
        """
        Initialize the predictor with a model from Hugging Face Hub.
        
        Args:
            model_name: Hugging Face model ID (default: '0khacha/darija-toxicity-classifier')
        
        Raises:
            RuntimeError: If the model fails to load from Hugging Face
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        print(f"☁️  Loading model from Hugging Face Hub: {model_name}")
        
        # Load Tokenizer & Model from Hugging Face
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        except Exception as e:
            raise RuntimeError(
                f"Failed to load model from Hugging Face: '{model_name}'.\n"
                f"Please check your internet connection and verify the model exists.\n"
                f"Error: {e}"
            )

        self.model.to(self.device)
        self.model.eval()
        print(f"Model loaded successfully from Hugging Face: {model_name}")

        # Load Labels
        if hasattr(self.model.config, 'id2label') and self.model.config.id2label:
            self.id_to_label = {int(k): v for k, v in self.model.config.id2label.items()}
        else:
            self.id_to_label = {0: 'Safe', 1: 'Toxic'}

    def predict_toxicity(self, text: str) -> Tuple[str, Dict[str, float]]:
        """
        Predict toxicity of Darija/Arabizi text.
        
        The text is automatically cleaned using DarijaCleaner before prediction.
        
        Args:
            text: Input text in Darija or Arabizi
        
        Returns:
            A tuple containing:
                - predicted_label (str): 'Safe' or 'Toxic'
                - probs_dict (Dict[str, float]): Probability scores for each class
        
        Example:
            >>> predictor = DarijaPredictor()
            >>> label, probs = predictor.predict_toxicity("weld l7ram")
            >>> print(f"Prediction: {label}")
            Prediction: Toxic
            >>> print(f"Probabilities: {probs}")
            Probabilities: {'Safe': 0.0234, 'Toxic': 0.9766}
        """
        if not text or not isinstance(text, str):
            return "Invalid Input", {}

        # Clean the text using DarijaCleaner
        cleaned_text = DarijaCleaner.clean_text(text)
        
        # Tokenize and prepare inputs
        inputs = self.tokenizer(cleaned_text, return_tensors="pt", truncation=True, max_length=512)
        inputs = {key: val.to(self.device) for key, val in inputs.items()}

        # Get model predictions
        with torch.no_grad():
            outputs = self.model(**inputs)

        # Calculate probabilities
        probs = F.softmax(outputs.logits, dim=-1)
        predicted_class_id = torch.argmax(probs, dim=-1).item()
        
        predicted_label = self.id_to_label.get(predicted_class_id, "Unknown")

        # Convert probabilities to dictionary
        probs_list = probs.squeeze().tolist()
        if isinstance(probs_list, float): 
            probs_list = [1.0 - probs_list, probs_list]

        probs_dict = {
            self.id_to_label.get(i, f"Label_{i}"): round(p, 4) 
            for i, p in enumerate(probs_list)
        }

        return predicted_label, probs_dict