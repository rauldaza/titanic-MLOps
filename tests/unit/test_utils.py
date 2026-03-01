import pytest
from components.utils import load_yaml
import yaml

class TestUtils:
    def test_load_yaml(self, tmp_path):
        data = {'key1': 'value1', 'key2': [1, 2]}
        file_path = tmp_path / 'test.yaml'
        with open(file_path, 'w') as file:
            yaml.dump(data, file)

        assert load_yaml(file_path) == data

    def test_load_yaml_not_found(self):
        with pytest.raises(FileNotFoundError):
            load_yaml('non_existent_file.yaml')