import pytest
import pandas
import numpy as np

from components.data_validation import SchemaValidator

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
def schema_validator(schema):
    return SchemaValidator(schema)

class TestSchemaValidator:
    def test_missing_columns_schema(self):
        schema = {
            'target': {'name': 'target', 'dtype': 'integer'},
            'primary_key': 'col1',
        }
        with pytest.raises(KeyError):
            SchemaValidator(schema)

    def test_get_columns(self, schema, schema_validator):

        expected_columns = {
            'col1': {'name': 'col1', 'dtype': 'integer', 'nullable': False},
            'col2': {'name': 'col2', 'dtype': 'string', 'nullable': False},
            'col3': {'name': 'col3', 'dtype': 'float', 'nullable': False},
            'col4': {'name': 'col4', 'dtype': 'boolean', 'nullable': False},
        }
        columns = schema_validator._get_columns(schema['columns'])
        assert columns == expected_columns

    def test_validate_columns(self, df, schema_validator):
        errors = schema_validator._validate_columns(df)
        assert not errors

    def test_validate_columns_missing(self, df, schema_validator):
        df_missing_column = df.drop(columns='col1')
        errors = schema_validator._validate_columns(df_missing_column)
        assert errors == [{
            'type': 'missing_columns',
            'columns': {'col1'}
        }]

    def test_validate_columns_extra(self, df, schema_validator):
        df['col5'] = 1
        errors = schema_validator._validate_columns(df)
        assert errors == [{
            'type': 'extra_columns',
            'columns': {'col5'}
        }]

    def test_validate_types(self, df, schema_validator):
        errors = schema_validator._validate_types(df)
        assert not errors

    def test_validate_types_mismatch(self, df, schema_validator):
        df['col1'] = df['col1'].astype(np.float64)
        errors = schema_validator._validate_types(df)
        assert errors == [{
            'type': 'type_mismatch',
            'column': 'col1',
            'expected': 'integer',
            'found': np.float64,
        }]

    def test_validate_nullable(self, df, schema_validator):
        errors = schema_validator._validate_nullable(df)
        assert not errors

    def test_validate_non_nullable(self, df, schema_validator):
        df.loc[0,'col3'] = np.nan
        errors = schema_validator._validate_nullable(df)
        assert errors == [{
            'type': 'null_values',
            'column': 'col3',
        }]

    def test_validate_nullable_schema_error(self, df, schema):
        columns_schema = schema['columns']
        columns_schema[0]['nullable'] = 'not_bool'
        with pytest.raises(ValueError):
            SchemaValidator(schema)._validate_nullable(df)

    def test_validate(self, df, schema_validator):
        errors = schema_validator.validate(df)
        assert not errors

    def test_validate_primary_key(self, df, schema_validator):
        errors = schema_validator._validate_primary_key(df)
        assert not errors

    def test_validate_primary_key_duplicated_value(self, df, schema_validator):
        df.loc[0,'col1'] = df.loc[1,'col1']
        errors = schema_validator._validate_primary_key(df)
        assert errors == [{
            'type': 'duplicate_primary_key',
            'column': 'col1',
        }]

    def test_run_validation(self, df, schema_validator):
        errors = schema_validator._run_validation(df)
        assert not errors

    def test_get_allowed_columns(self, schema_validator):
        allowed_columns = {
            'col1': {'name': 'col1', 'dtype': 'integer', 'nullable': False},
            'col2': {'name': 'col2', 'dtype': 'string', 'nullable': False},
            'col3': {'name': 'col3', 'dtype': 'float', 'nullable': False},
            'col4': {'name': 'col4', 'dtype': 'boolean', 'nullable': False},
            'target': {'name': 'target', 'dtype': 'integer', 'nullable': False}
        }
        assert allowed_columns == schema_validator.allowed_columns

    def test_get_allowed_columns_no_target(self, schema):
        allowed_columns = {
            'col1': {'name': 'col1', 'dtype': 'integer', 'nullable': False},
            'col2': {'name': 'col2', 'dtype': 'string', 'nullable': False},
            'col3': {'name': 'col3', 'dtype': 'float', 'nullable': False},
            'col4': {'name': 'col4', 'dtype': 'boolean', 'nullable': False},
        }
        del schema['target']
        assert allowed_columns == SchemaValidator(schema, include_target=False).allowed_columns

    def test_missing_target_schema(self, schema):
        del schema['target']
        with pytest.raises(KeyError):
            SchemaValidator(schema)