# Fine-tuning LLM & Building a UI

This repository contains the source code for Lab 2 of the course KTH ID2223 Scalable Machine Learning and Deep Learning. The project involves fine-tuning a Large Language Model (LLM) and deploying a serverless UI for inference.

## 🔗 Live Demo
Check out the live inference app on Hugging Face Spaces:
**[Hugging Face Space: ID2223-Lab2](https://huggingface.co/spaces/wenboxia/ID2223-Lab2)**

## 📂 Project Structure

- **`Finetuning_Llama_3_2_1B.ipynb`**: The Google Colab notebook used to fine-tune the model using the Unsloth library.
- **`app.py`**: The Gradio application script that runs the inference interface on Hugging Face Spaces.
- **`requirements.txt`**: Python dependencies required to run the inference app.

## 🚀 Task 1: Fine-tuning and Pipeline

### 1. Model and Dataset
- **Base Model**: [unsloth/Llama-3.2-1B-Instruct](https://huggingface.co/unsloth/Llama-3.2-1B-Instruct). A lightweight 1B parameter model optimized for instruction following.
- **Dataset**: [mlabonne/FineTome-100k](https://huggingface.co/datasets/mlabonne/FineTome-100k). A high-quality instruction-tuning dataset.
- **Method**: We used **LoRA (Low-Rank Adaptation)** for efficient fine-tuning using the [Unsloth](https://github.com/unslothai/unsloth) library, which accelerates training and reduces memory usage.

### 2. Training Details
The model was trained on a **Tesla T4 GPU** (Google Colab Free Tier).
- **Quantization**: 4-bit loading (to fit in GPU memory).
- **LoRA Config**: Rank (r) = 8, Alpha = 16.
- **Data Subset**: Trained on the first 3,000 samples of the dataset to demonstrate the pipeline within compute limits.

### 3. Inference UI
The User Interface is built using **Gradio**. It loads the fine-tuned LoRA adapters on top of the base model using CPU resources on Hugging Face Spaces.

---

## 📈 Task 2: Analysis on Improving Model Performance

As per the assignment requirements, the following section describes methods to improve the scalability and performance of the pipeline using Model-centric and Data-centric approaches.

### (a) Model-Centric Approach
This approach focuses on improving the model architecture and training hyperparameters while keeping the data fixed.

1.  **Hyperparameter Tuning**:
    - **LoRA Rank (r) & Alpha**: In this lab, we used a relatively low rank (`r=8`). Increasing the rank (e.g., to 16, 32, or 64) allows the adapter to learn more complex features, potentially improving the model's ability to follow nuanced instructions, though at the cost of slightly higher memory usage.
    - **Epochs & Learning Rate**: The current model was trained for limited steps (approx 1 epoch equivalent or less) to ensure quick execution. A formal hyperparameter search for the optimal learning rate and increasing the number of training epochs would likely reduce the validation loss further.

2.  **Model Architecture**:
    - **Upscaling the Base Model**: We currently use `Llama-3.2-1B` for speed. Switching to a larger foundation model, such as `Llama-3.2-3B` or `Llama-3.1-8B`, would significantly improve reasoning capabilities and generation quality, provided sufficient GPU VRAM is available for training (e.g., using A100 GPUs) and inference.
    - **Full Fine-Tuning**: Instead of PEFT (LoRA), performing full fine-tuning (updating all weights) could yield better performance for specific domains, although it requires significantly more computational resources.

### (b) Data-Centric Approach
This approach focuses on improving the quality and quantity of the data used to train the model.

1.  **Dataset Size**:
    - **Full Dataset Training**: The current implementation restricts training to `split="train[:3000]"`. The `FineTome-100k` dataset contains 100,000 samples. Utilizing the full dataset would expose the model to a much wider variety of instructions and scenarios, significantly improving its generalization capabilities.

2.  **Data Quality & Filtering**:
    - **Instruction Diversity**: Analyzing the dataset to ensure a balanced distribution of task types (e.g., creative writing, coding, logical reasoning). If the model fails at specific tasks (e.g., coding), we could curate a new dataset that oversamples those specific weak points.
    - **Data Cleaning**: Implementing a preprocessing step to remove low-quality, ambiguous, or extremely short prompts from the dataset before training to ensure the model learns from high-quality examples ("Garbage In, Garbage Out").# KTH_ID2223_lab2


---

✍️ *Author: Wenbo Xia (KTH ID2223 — Lab 2 Fine-tuning LLM & Building a UI, 2025)*
