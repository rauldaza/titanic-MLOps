from sklearn.model_selection import ParameterGrid
import random

from components.evaluate import evaluate

def hyperparameter_search(X_train, y_train, X_val, y_val, config, model, params_quantity=10):
    tunable_params = config.get('tunable')
    if tunable_params is None:
        raise ValueError("Tunable parameters not found in config")
    fixed_params = config.get('fixed')
    if fixed_params is None:
        raise ValueError("Fixed parameters not found in config")
    
    tunable_param_grid = ParameterGrid(tunable_params)
    params_quantity = min(params_quantity, len(tunable_param_grid))
    sampled_params = random.sample(list(tunable_param_grid), params_quantity)
    
    results = []
    for sampled_param in sampled_params:
        model_instance = model({**sampled_param, **fixed_params})
        model_instance.train(X_train, y_train, X_val, y_val)
        metrics, roc = evaluate(model_instance, X_val, y_val)
        result = { 
            'model': model_instance,
            'metrics': metrics,
            'roc': roc,
            'tunable_params': sampled_param,
            'fixed_params': fixed_params
        }
        results.append(result)
    return results