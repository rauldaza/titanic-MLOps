import numpy as np

def champion_choosing(models):
    for name, performance in models.items():
        metrics = performance.get('metrics')
        if metrics is None:
            raise ValueError(f'Metrics is not in {name}')
        auc = metrics.get('auc')
        if auc is None:
            raise ValueError(f'AUC is not in {name}')
    
    name = max(models, key=lambda model: models[model]['metrics']['auc'])
    return {
        'name': name,
        'auc': models[name]['metrics']['auc']
    }

def compare_with_production(prod_model, candidate_model, threshold):

    prod_metrics = prod_model.get("metrics")
    cand_metrics = candidate_model.get("metrics")

    if prod_metrics is None or cand_metrics is None:
        raise ValueError("Metrics missing from model")

    prod_auc = prod_metrics.get("auc")
    cand_auc = cand_metrics.get("auc")

    if prod_auc is None or cand_auc is None:
        raise ValueError("AUC metric missing")

    delta = (cand_auc - prod_auc)
    return {
        'promote': delta > threshold,
        'candidate_auc': cand_auc,
        'production_auc': prod_auc,
        'improvement': delta
    }