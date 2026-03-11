from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, accuracy_score, roc_curve, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import json

def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_probs = model.predict_proba(X_test)

    precision, recall, fscore, _ = precision_recall_fscore_support(y_test, y_pred, average='binary')
    accuracy = accuracy_score(y_test, y_pred)
    
    auc = roc_auc_score(y_test, y_probs[:,1])
    fpr, tpr, thresholds = roc_curve(y_test, y_probs[:,1])
    
    conf_matrix = confusion_matrix(y_test, y_pred, normalize='true')
    (tn, fp, fn, tp) = conf_matrix.ravel().tolist()
    
    metrics = {
        'precision': precision,
        'recall': recall,
        'accuracy': accuracy,
        'fscore': fscore,
        'auc': auc,
        'tn': tn,
        'fp': fp,
        'fn': fn,
        'tp': tp
    }
    roc = {
        'tpr': tpr.tolist(),
        'fpr': fpr.tolist(),
        'thresholds': thresholds.tolist()
    }

    return metrics, roc

