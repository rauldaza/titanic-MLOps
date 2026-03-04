import pandas as pd
from pandas.api.types import is_integer_dtype, is_float_dtype, is_string_dtype, is_bool_dtype
import numpy as np
from abc import ABC, abstractmethod
import logging

from components.utils import load_yaml
from components.exceptions import DataContractException

logger = logging.getLogger(__name__)

class BaseSchemaValidator(ABC):
    def __init__(self, schema):
        self.schema = schema
        
        columns_schema = schema['columns']
        if columns_schema is None:
            raise KeyError('Schema is missing columns key')

        self.columns = self._get_columns(columns_schema)
        self.allowed_columns = self._get_allowed_columns()

    def _get_columns(self, columns_schema):
        return {column_info['name']: column_info for column_info in columns_schema}

    @abstractmethod
    def _get_allowed_columns(self):
        pass
    
    def _validate_columns(self, df):
        errors = []
        columns = set(self.allowed_columns.keys())
        columns_df = set(df.columns)

        missing_columns = columns - columns_df
        extra_columns = columns_df - columns

        if missing_columns:
            errors.append({
                'type': 'missing_columns',
                'columns': missing_columns,
            })

        if extra_columns:
            errors.append({
                'type': 'extra_columns',
                'columns': extra_columns,
            })

        return errors

    def _validate_types(self, df):
        errors = []
        for column_info in self.columns.values():
            column_name = column_info['name']
            column_type = column_info['dtype']

            check_method = {
                'integer': is_integer_dtype,
                'float': is_float_dtype,
                'string': is_string_dtype,
                'boolean': is_bool_dtype,
            }

            if not check_method[column_type](df[column_name]):
                errors.append({
                    'type': 'type_mismatch',
                    'column': column_name,
                    'expected': column_type,
                    'found': df[column_name].dtype,
                })

        return errors

    def _validate_nullable(self, df):
        errors = []
        for column_info in self.columns.values():
            column_name = column_info['name']

            column_nullable = column_info['nullable']
            if not isinstance(column_nullable, bool):
                raise ValueError('Schema "nullable" must be boolean')
            
            if column_nullable:
                continue

            df_column_has_nulls = df[column_name].isnull().any()
            if df_column_has_nulls:
                errors.append({
                    'type': 'null_values',
                    'column': column_name,
                })

        return errors

    @abstractmethod
    def _run_validation(self, df):
        pass

    def validate(self, df):
        errors = self._run_validation(df)
        if errors:
            raise DataContractException(errors)

class RawSchemaValidator(BaseSchemaValidator):
    def __init__(self, schema):
        super().__init__(schema)

    def _get_allowed_columns(self):
        return self.columns | {self.schema['target']['name']: self.schema['target']}
    
    def _validate_primary_key(self, df):
        errors = []
        primary_key = self.schema['primary_key']
        df_primary_key_has_duplicates = df[primary_key].duplicated().any()
        if df_primary_key_has_duplicates:
            errors.append({
                'type': 'duplicate_primary_key',
                'column': primary_key,
            })

        return errors

    def _run_validation(self, df):
        errors = []
        logger.debug('Validating columns')
        errors.extend(self._validate_columns(df))
        logger.debug('Validating types')
        errors.extend(self._validate_types(df))
        logger.debug('Validating null values')
        errors.extend(self._validate_nullable(df))
        logger.debug('Validating primary key')
        errors.extend(self._validate_primary_key(df))
        return errors
