import matplotlib.pyplot as plt
import pandas as pd
import os

def plot_learning_curves(csv_path='reports/learning_curves.csv', out_dir='reports'):
    df = pd.read_csv(csv_path)
    metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
    models = df['model'].unique()
    for model in models:
        df_model = df[df['model'] == model]
        folds = df_model['fold'].values
        for metric in metrics:
            plt.figure(figsize=(7, 5))
            plt.plot(folds, df_model[f'train_{metric}'], marker='o', label=f'Train {metric}')
            plt.plot(folds, df_model[f'val_{metric}'], marker='o', label=f'Val {metric}')
            plt.title(f'{model} - {metric.capitalize()} per Fold')
            plt.xlabel('Fold')
            plt.ylabel(metric.capitalize())
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            out_path = os.path.join(out_dir, f'{model}_learning_curve_{metric}.png')
            plt.savefig(out_path)
            plt.close()
            print(f'Saved plot: {out_path}')

print('\nGenerating learning curve plots...')
plot_learning_curves()