# Bird Species Classification (CUB-200): ResNet50 vs a Vision LLM

A PyTorch ResNet50 fine-tuned to classify 200 bird species, compared with a vision LLM (Qwen via Groq) on the same 20 test images, with a Gradio app that shows both predictions side by side.

## Results

- **Test accuracy:** 82.3% on 1,770 held-out images
- **Same 20 test images:** ResNet50 got 18/20 correct and Qwen got 4/20.
- Both models were correct on 3 images.
- Only ResNet50 was correct on 15 images.
- Only Qwen was correct on 1 image.
- Both models were wrong on 1 image.

## Dataset

Caltech-UCSD Birds-200-2011 (CUB-200-2011), containing 200 bird species, from Kaggle (`wenewone/cub2002011`). The dataset was split into training, validation, and test sets using a stratified 70/15/15 split.

## Method

- Pretrained ResNet50 (ImageNet weights) with a new 200-class final layer.
- PyTorch implementation using AdamW optimizer, cosine learning-rate schedule, 50 epochs, and data augmentation.
- The checkpoint with the best validation accuracy was kept.
- The model was initially trained using a Google Colab T4 GPU. Subsequent testing was performed using the CPU without retraining.
- The LLM used was Qwen (`qwen/qwen3.8-27b`), accessed through Groq's API. It was given the same 200-species list in its prompt, so both systems chose from the same options.

## Files

- `bird_classification.ipynb`: Full code with outputs.
- `bird_classification.pdf`: PDF export of the notebook code and results.
- `llm_comparison.csv`: Per-image results for the 20-image comparison.

## How to Run

1. Open the notebook in Google Colab and select a GPU runtime.
2. Add a Colab secret named `GROQ_API_KEY` and enable notebook access to the secret.
3. Run the notebook cells. The notebook downloads the dataset, trains the model, performs the AI comparison, and launches the Gradio app.

The trained weights (about 96 MB) are not included in this repository. Running the notebook from the beginning retrains the model.
