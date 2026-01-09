import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import math

def evaluate(model, dataset):
    loss, accuracy, precision, recall = model.evaluate(dataset)
    
    print(f"\n Loss: {loss} Accuracy: {accuracy*100:.2f}% Precision: {precision*100:.2f}% Recall: {recall*100:.2f}%")
    return (loss, accuracy, precision, recall)

def display_confusion_matrix(model, dataset, class_names, plot_title=""):
    y_pred = []
    y_true = []

    for images, labels in dataset:
        preds = model.predict(images)
        y_pred.extend(np.argmax(preds, axis=1))
        y_true.extend(np.argmax(labels, axis=1))
    
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))

    if plot_title:
        plt.suptitle(plot_title)
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names,
                yticklabels=class_names)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.show()
    return cm

def display_history(history, plot_title=""):
    # Plot training & validation accuracy values
    metrics = list(history.keys())
    num_rows = math.ceil(len(metrics) / 2)
    plt.figure(figsize=(12, 5*num_rows))

    if plot_title:
        plt.suptitle(plot_title)

    i = 1
    for metric in metrics:
        if "val" in metric:
            continue
        plt.subplot(num_rows, 2, i)
        plt.plot(history[metric], label=metric)
        plt.plot(history[f"val_{metric}"], label=f"val_{metric}")
        plt.title(f"Model {metric}")
        plt.xlabel('epoch')
        plt.ylabel(metric)
        plt.legend()
        i += 1
    
    plt.show()

def inspect_model_confusion(model, dataset, target_class, class_names, mode="pred"):
    target_idx = class_names.index(target_class)
    plt.figure(figsize=(15, 10))
    count = 0

    # title based on mode
    title_map = {
        "pred": f"Predicted '{target_class}' samples",
        "true": f"True '{target_class}' samples",
        "errors": f"Errors involving '{target_class}'"
    }
    plt.suptitle(title_map.get(mode, "Model Analysis"), fontsize=16)

    for images, labels in dataset:
        preds = model.predict(images)
        pred_classes = np.argmax(preds, axis=1)
        true_classes = np.argmax(labels, axis=1)

        for i in range(len(images)):
            # Filter logic
            show_image = False
            if mode == "pred" and pred_classes[i] == target_idx:
                show_image = True
            elif mode == "true" and true_classes[i] == target_idx:
                show_image = True
            elif mode == "errors" and (pred_classes[i] == target_idx or true_classes[i] == target_idx) and pred_classes[i] != true_classes[i]:
                show_image = True

            if show_image:
                count += 1
                ax = plt.subplot(4, 4, count)
                
                confidence = 100 * np.max(preds[i])
                ax.imshow(images[i].numpy().astype("uint8"))
                
                is_correct = (pred_classes[i] == true_classes[i])
                color = "green" if is_correct else "red"
                
                # Labeling logic
                display_label = f"True: {class_names[true_classes[i]]}\nPred: {class_names[pred_classes[i]]}\nConf: {confidence:.1f}%"
                
                ax.set_title(display_label, color=color, fontsize=8, fontweight='bold')
                ax.axis("off")

            if count >= 16: break
        if count >= 16: break

    plt.tight_layout()
    plt.show()