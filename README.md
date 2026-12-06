# Bird Species Classification (CUB-200): ResNet50 vs a Vision LLM

A PyTorch ResNet50 fine-tuned to classify 200 bird species, compared with a vision LLM (Qwen via Groq) on the same 20 test images, with a Gradio app that shows both predictions side by side.

## Results
- **Test accuracy:** 83.2% on 1,770 held-out images
- **Same 20 test images:** ResNet50 got 19/20 and Qwen got 5/20
- On the 20 images, both were right on 4, only the ResNet on 15, only Qwen on 1, and neither on 0.

## Dataset
Caltech-UCSD Birds-200-2011 (CUB-200-2011), 200 species, from Kaggle (`wenewone/cub2002011`). Split 70/15/15 (train/validation/test) with a fixed seed.

## Method
- Pretrained ResNet50 (ImageNet weights) with a new 200-class final layer
- AdamW optimizer, cosine learning-rate schedule, 50 epochs, data augmentation
- The checkpoint with the best validation accuracy was kept
- The LLM is `qwen/qwen3.8-27b`, accessed through Groq's API. It was given the same 200-species list in its prompt, so both systems chose from the same options.

## Files
- `bird_classifier.ipynb`: full code with outputs
- `bird_classifier.pdf`: PDF export of the notebook
- `llm_comparison.csv`: per-image results for the 20-image comparison

## How to run
1. Open the notebook in Google Colab and select a GPU runtime.
2. Add a Colab secret named `GROQ_API_KEY` (a free key from console.groq.com) and turn on notebook access.
3. Run all cells. The notebook downloads the dataset, trains the model, runs the comparison, and launches the app.

The trained weights (about 96 MB) are not included in this repo. Running the notebook retrains them.
