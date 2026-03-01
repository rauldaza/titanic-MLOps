from components.exceptions import DataContractException
import pytest

class TestDataContractException:
    def test_base_exception_message(self):
        data_contract_exception = DataContractException(
            [{'type': 'test1'}]
        )
        message = data_contract_exception.message
        assert 'Type: test1' in message
        assert 'Column: ' not in message
        assert 'Columns: ' not in message
        assert 'Expected: ' not in message
        assert 'Found: ' not in message

    def test_multiple_errors_message(self):
        data_contract_exception = DataContractException(
            [{'type': 'test1'}, {'type': 'test2'}]
        )
        message = data_contract_exception.message
        assert 'Type: test1' in message and 'Type: test2' in message
        assert 'Column: ' not in message
        assert 'Columns: ' not in message
        assert 'Expected: ' not in message
        assert 'Found: ' not in message

    def test_column_error_message(self):
        data_contract_exception = DataContractException(
            [{'type': 'test1', 'column': 'test_column'}]
        )
        message = data_contract_exception.message
        assert 'Type: test1' in message
        assert 'Column: test_column' in message
        assert 'Columns: ' not in message
        assert 'Expected: ' not in message
        assert 'Found: ' not in message
    
    def test_columns_error_message(self):
        data_contract_exception = DataContractException(
            [{'type': 'test1', 'columns': ['test_column1', 'test_column2']}]
        )
        message = data_contract_exception.message
        assert 'Type: test1' in message
        assert 'Column: ' not in message
        assert 'Columns: [\'test_column1\', \'test_column2\']' in message
        assert 'Expected: ' not in message
        assert 'Found: ' not in message

    def test_expected_error_message(self):
        data_contract_exception = DataContractException(
            [{'type': 'test1', 'expected': 'test_expected'}]
        )
        message = data_contract_exception.message
        assert 'Type: test1' in message
        assert 'Column: ' not in message
        assert 'Columns: ' not in message
        assert 'Expected: test_expected' in message
        assert 'Found: ' not in message

    def test_found_error_message(self):
        data_contract_exception = DataContractException(
            [{'type': 'test1', 'found': 'test_found'}]
        )
        message = data_contract_exception.message
        assert 'Type: test1' in message
        assert 'Column: ' not in message
        assert 'Columns: ' not in message
        assert 'Expected: ' not in message
        assert 'Found: test_found' in message

    def test_multiple_keys_error_message(self):
        data_contract_exception = DataContractException(
            [{
                'type': 'test1', 
                'column': 'test_column', 
                'columns': ['test_column1', 'test_column2'], 
                'expected': 'test_expected', 
                'found': 'test_found'
            }]
        )
        message = data_contract_exception.message
        assert 'Type: test1' in message
        assert 'Column: test_column' in message
        assert 'Columns: [\'test_column1\', \'test_column2\']' in message
        assert 'Expected: test_expected' in message
        assert 'Found: test_found' in message

    def test_not_type_key_error(self):
        with pytest.raises(KeyError):
            DataContractException([{}])