from components.feature_engineering import FeatureEngineering
import pytest
import pandas as pd

@pytest.fixture
def feature_engineering(config):
    return FeatureEngineering(config)

@pytest.fixture
def df():
    data = {
        'Name': ['Braund, Mr. Owen Harris', 'Cumings, Mrs. John Bradley (Florence Briggs Thayer)', 'Heikkinen, Miss. Laina'],
        'Cabin': ['CA85', 'C123', 'E46'],
        'SibSp': [1, 2, 0],
        'Parch': [0, 1, 0],
        'Age': [22, 38, 26]
    }
    return pd.DataFrame(data)

@pytest.fixture
def config():
    return {
        'drop_features': ['Name', 'Cabin', 'SibSp', 'Parch']
    }

class TestFeatureEngineering:
    def test_init_no_config(self):
        with pytest.raises(ValueError):
            FeatureEngineering(None)

    def test_init_no_drop_features(self):
        with pytest.raises(ValueError):
            FeatureEngineering({})

    def test_add_honorific(self, feature_engineering, df):
        df = feature_engineering._add_honorific(df)
        assert 'honorific' in df.columns
        assert df['honorific'].tolist() == ['Mr', 'Mrs', 'Miss']

    def test_extract_cabin(self, feature_engineering, df):
        df = feature_engineering._extract_cabin(df)
        assert 'cabin_level' in df.columns
        assert 'cabin_number' in df.columns
        assert df['cabin_level'].tolist() == ['CA', 'C', 'E']
        assert df['cabin_number'].tolist() == ['85', '123', '46']

    def test_add_family_size(self, feature_engineering, df):
        df = feature_engineering._add_family_size(df)
        assert 'family_size' in df.columns
        assert df['family_size'].tolist() == [1, 3, 0]

    def test_drop_features(self, feature_engineering, df):
        df = feature_engineering._drop_features(df)
        assert 'Name' not in df.columns
        assert 'Cabin' not in df.columns
        assert 'SibSp' not in df.columns
        assert 'Parch' not in df.columns

    def test_transform(self, feature_engineering, df):
        df = feature_engineering.transform(df)
        assert 'honorific' in df.columns
        assert 'cabin_level' in df.columns
        assert 'cabin_number' in df.columns
        assert 'family_size' in df.columns
        assert 'Age' in df.columns
        assert 'Name' not in df.columns
        assert 'Cabin' not in df.columns
        assert 'SibSp' not in df.columns
        assert 'Parch' not in df.columns