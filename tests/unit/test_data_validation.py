import pytest
import pandas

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
                {'name': 'col1', 'dtype': 'integer', 'nullable': 'false'},
                {'name': 'col2', 'dtype': 'string', 'nullable': 'false'},
                {'name': 'col3', 'dtype': 'float', 'nullable': 'false'},
                {'name': 'col4', 'dtype': 'boolean', 'nullable': 'false'},
            ],
            'target': {'name': 'target', 'dtype': 'integer', 'nullable': 'false'},
            'primary_key': 'col1'
        }

class TestBaseSchemaValidator:
    def test_missing_columns_schema(self):
        schema = {
            'target': {'name': 'target', 'dtype': 'integer'},
            'primary_key': 'col1',
        }
        with pytest.raises(KeyError):
            MockBaseSchemaValidator(schema)

    def test_get_columns(self, schema):

        expected_columns = {
            'col1': {'name': 'col1', 'dtype': 'integer', 'nullable': 'false'},
            'col2': {'name': 'col2', 'dtype': 'string', 'nullable': 'false'},
            'col3': {'name': 'col3', 'dtype': 'float', 'nullable': 'false'},
            'col4': {'name': 'col4', 'dtype': 'boolean', 'nullable': 'false'},
        }

        base_schema_validator = MockBaseSchemaValidator(schema)
        columns = base_schema_validator._get_columns(schema['columns'])
        assert columns == expected_columns

    def test_validate_columns(self, df, schema):
        base_schema_validator = MockBaseSchemaValidator(schema)
        errors = base_schema_validator._validate_columns(df)
        assert not errors

    def test_validate_types(self, df, schema):
        base_schema_validator = MockBaseSchemaValidator(schema)
        errors = base_schema_validator._validate_types(df)
        assert not errors

    def test_validate_nullable(self, df, schema):
        base_schema_validator = MockBaseSchemaValidator(schema)
        errors = base_schema_validator._validate_nullable(df)
        assert not errors

    def test_validate(self, df, schema):
        base_schema_validator = MockBaseSchemaValidator(schema)
        errors = base_schema_validator.validate(df)
        assert not errors