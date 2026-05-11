# 📘 Arabic Dialect Converter

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red)
![HuggingFace](https://img.shields.io/badge/Transformers-AI-yellow)
![Status](https://img.shields.io/badge/Status-Active-green)

---

## Demo

![App Demo](assets/demo.gif)

---

## Project Overview

The **Arabic Dialect Converter** is an intelligent AI-powered system that converts Arabic dialect text into **Modern Standard Arabic (MSA)** using a Seq2Seq deep learning model.

### Project Goals

* Convert informal spoken Arabic into formal written Arabic (MSA)
* Support Natural Language Processing (NLP) applications for Arabic

---

## Model Used

This project uses a pre-trained transformer model from entity["company","Hugging Face","AI model hosting platform"]:

* **Model Name:** Murhaf/AraT5-MSAizer
* **Model Link:** [https://huggingface.co/Murhaf/AraT5-MSAizer](https://huggingface.co/Murhaf/AraT5-MSAizer)

This model is a fine-tuned version of T5 designed specifically for Arabic dialect-to-MSA conversion tasks.

---

## Technologies Used

* Python 
* Streamlit (Interactive Web UI)
* Hugging Face Transformers 
* PyTorch 
* Natural Language Processing (NLP)
* Regular Expressions (Regex)
* Emoji Cleaning
* Arabic Text Normalization

---

## Installation & Setup

### Clone the repository

```bash
git clone https://github.com/The-Misery-here/arabic-dialect-converter.git
cd arabic-dialect-converter
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the application

```bash
streamlit run app.py
```

---

## Features

*  Convert Arabic dialect to Modern Standard Arabic (MSA)
*  Advanced text preprocessing (emoji + noise removal)
*  Real-time text statistics (words & characters)
*  Clean and responsive Arabic RTL interface
*  Fast inference using pre-trained transformer model

---

## Future Improvements

* Improve accuracy for Saudi dialect specifically
* Add dialect classification (Saudi / Egyptian / Levantine)
* Add Speech-to-Text input support
* Provide REST API for developers
* Fine-tune with larger Arabic datasets

---

## Project Summary

This project leverages deep learning to bridge the gap between Arabic dialects and Modern Standard Arabic, making informal text more accessible and useful for NLP applications. It combines AI model inference with an interactive Streamlit interface for easy and practical usage.

---

## Notes

If you like this project, consider giving it a ⭐ on GitHub to support future improvements.
