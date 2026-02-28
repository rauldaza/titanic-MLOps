import pandas as pd
import yaml
import os

def load_yaml(file_path):
    with open(file_path, 'r') as file:
        return yaml.safe_load(file)

def columns_from_schema(schema):
    columns = schema.get('columns', None)
    if columns is None:
        raise ValueError('Schema is missing columns key')
    return columns

def validate_columns(df, schema):
    columns = columns_from_schema(schema)

    columns_df = set(df.columns)
    columns_schema = set()
    
    for column_info in columns:
        column_name = column_info.get('name', None)
        
        if column_name is None:
            raise KeyError('Column is missing name key')

        columns_schema.add(column_name)

    return columns_df == columns_schema

def validate_types(df, schema):
    columns = columns_from_schema(schema)

    for column_info in columns:
        column_name = column_info.get('name', None)
        column_type = column_info.get('dtype', None)

        if column_name is None:
            raise KeyError('Column is missin name key')

        if column_type is None:
            raise KeyError('Column is missing dtype key')

        if df[column_name].dtype != column_type:
            raise Exception(f'Column {column_name} has dtype {df[column_name].dtype}, expected {column_type}')

    return True

def validate_target(df, schema):
    target = schema.get('target', None)

    if target is None:
        raise KeyError('Schema is missing target key')

    target_name = target[0].get('name', None)
    target_type = target[0].get('dtype', None)

    if target_name is None:
        raise KeyError('Schema is missing target name key')

    if target_type is None:
        raise KeyError('Schema is missing target dtype key')

    if target_name not in df.columns:
        raise Exception(f'Column {target_name} is missing in dataframe')

    if df[target_name].dtype != target_type:
        raise TypeError(f'Column {target_name} has dtype {df[target_name].dtype}, expected {target_type}')

    return True

def data_contract(df, schema, target=True):
    validate_columns(df, schema)
    validate_types(df, schema)

    if target:
        validate_target(df, schema)
    
    return True

if __name__ == '__main__':

    df = pd.read_csv('data/train.csv')

    schema = load_yaml('data_contracts/raw_schema.yaml')

    try:
        data_contract(df, schema)
    except Exception as e:
        print(e)
