import pytest
import pandas
import numpy as np

from components.data_validation import BaseSchemaValidator, RawSchemaValidator

class MockBaseSchemaValidator(BaseSchemaValidator):
    def _get_allowed_columns(self):
        return self.columns | {self.schema['target']['name']: self.schema['target']}
    
    def _run_validation(self, df):
        return []

@pytest.fixture()
def df():
    return pandas.DataFrame({
        'col1': [1, 2, 3],
        'col2': ['a', 'b', 'c'],
        'col3': [1.0, 2.0, 3.0],
        'col4': [True, False, True],
        'target': [1, 2, 3],
    })

@pytest.fixture()
def schema():
    return  {
            'columns': [
                {'name': 'col1', 'dtype': 'integer', 'nullable': False},
                {'name': 'col2', 'dtype': 'string', 'nullable': False},
                {'name': 'col3', 'dtype': 'float', 'nullable': False},
                {'name': 'col4', 'dtype': 'boolean', 'nullable': False},
            ],
            'target': {'name': 'target', 'dtype': 'integer', 'nullable': False},
            'primary_key': 'col1'
        }

@pytest.fixture()
def base_schema_validator(schema):
    return MockBaseSchemaValidator(schema)

@pytest.fixture()
def raw_schema_validator(schema):
    return RawSchemaValidator(schema)

class TestBaseSchemaValidator:
    def test_missing_columns_schema(self):
        schema = {
            'target': {'name': 'target', 'dtype': 'integer'},
            'primary_key': 'col1',
        }
        with pytest.raises(KeyError):
            MockBaseSchemaValidator(schema)

    def test_get_columns(self, schema, base_schema_validator):

        expected_columns = {
            'col1': {'name': 'col1', 'dtype': 'integer', 'nullable': False},
            'col2': {'name': 'col2', 'dtype': 'string', 'nullable': False},
            'col3': {'name': 'col3', 'dtype': 'float', 'nullable': False},
            'col4': {'name': 'col4', 'dtype': 'boolean', 'nullable': False},
        }
        columns = base_schema_validator._get_columns(schema['columns'])
        assert columns == expected_columns

    def test_validate_columns(self, df, base_schema_validator):
        errors = base_schema_validator._validate_columns(df)
        assert not errors

    def test_validate_columns_missing(self, df, base_schema_validator):
        df_missing_column = df.drop(columns='col1')
        errors = base_schema_validator._validate_columns(df_missing_column)
        assert errors == [{
            'type': 'missing_columns',
            'columns': {'col1'}
        }]

    def test_validate_columns_extra(self, df, base_schema_validator):
        df['col5'] = 1
        errors = base_schema_validator._validate_columns(df)
        assert errors == [{
            'type': 'extra_columns',
            'columns': {'col5'}
        }]

    def test_validate_types(self, df, base_schema_validator):
        errors = base_schema_validator._validate_types(df)
        assert not errors

    def test_validate_types_mismatch(self, df, schema):
        df['col1'] = df['col1'].astype(np.float64)
        errors = MockBaseSchemaValidator(schema)._validate_types(df)
        assert errors == [{
            'type': 'type_mismatch',
            'column': 'col1',
            'expected': 'integer',
            'found': np.float64,
        }]

    def test_validate_nullable(self, df, base_schema_validator):
        errors = base_schema_validator._validate_nullable(df)
        assert not errors

    def test_validate_non_nullable(self, df, base_schema_validator):
        df.loc[0,'col3'] = np.nan
        errors = base_schema_validator._validate_nullable(df)
        assert errors == [{
            'type': 'null_values',
            'column': 'col3',
        }]

    def test_validate_nullable_schema_error(self, df, schema):
        columns_schema = schema['columns']
        columns_schema[0]['nullable'] = 'not_bool'
        with pytest.raises(ValueError):
            MockBaseSchemaValidator(schema)._validate_nullable(df)

    def test_validate(self, df, base_schema_validator):
        errors = base_schema_validator.validate(df)
        assert not errors

class TestRawSchemaValidator:
    def test_validate_primary_key(self, df, raw_schema_validator):
        errors = raw_schema_validator._validate_primary_key(df)
        assert not errors

    def test_validate_primary_key_duplicated_value(self, df, raw_schema_validator):
        df.loc[0,'col1'] = df.loc[1,'col1']
        errors = raw_schema_validator._validate_primary_key(df)
        assert errors == [{
            'type': 'duplicate_primary_key',
            'column': 'col1',
        }]

    def test_run_validation(self, df, raw_schema_validator):
        errors = raw_schema_validator._run_validation(df)
        assert not errors
        