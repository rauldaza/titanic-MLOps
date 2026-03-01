from components.exceptions import DataContractException
import pytest

class TestDataContractException:
    def test_data_contract_exception(self):
        with pytest.raises(DataContractException):
            raise DataContractException([{'type': 'test'}])

    def test_empty_errors(self):
        with pytest.raises(DataContractException):
            raise DataContractException([])