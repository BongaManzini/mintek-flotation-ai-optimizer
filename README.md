# Mintek Flotation AI Optimizer

**Discipline:** AI & Data Science

An AI model and plant optimization toolkit for predicting silica impurity and optimizing reagent dosing in iron ore flotation. Developed for the Mintek Grad Hackathon AI for Mineral Processing Optimisation challenge, the repository includes training and benchmarking scripts, plant optimization code, saved model artifacts, a Jupyter notebook, and web files.

## What it does

- Trains and benchmarks predictive models for silica impurity in iron ore flotation (`train_and_benchmark.py`)
- Optimizes reagent dosing for mineral processing operations (`flotation_plant_optimizer.py`)
- Saves trained outputs in `model_artifacts`
- Documents the end-to-end modeling workflow in `Mintek_Flotation_AI_Optimizer.ipynb` (generated via `build_student_notebook.py`)
- Includes challenge reference materials (`RESEARCH_AND_RESOURCES.md` and hackathon files) along with files in `web`

## Stack

- Python
- Jupyter Notebook (`Mintek_Flotation_AI_Optimizer.ipynb`)
- Dependencies defined in `requirements.txt`

## Running locally

1. Install dependencies from `requirements.txt`:

   ```bash
   pip install -r requirements.txt
   ```

2. Run the training and benchmarking pipeline or the plant optimizer:

   ```bash
   python train_and_benchmark.py
   python flotation_plant_optimizer.py
   ```

3. Open the notebook in Jupyter to explore the workflow interactively:

   ```bash
   jupyter notebook Mintek_Flotation_AI_Optimizer.ipynb
   ```
