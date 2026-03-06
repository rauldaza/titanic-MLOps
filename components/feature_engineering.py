import pandas as pd
import numpy as np

class FeatureEngineering:
    def __init__(self, config):
        self.config = config
        if config is None:
            raise ValueError('Config is required')
        if 'drop_features' not in config:
            raise ValueError('Config is missing drop_features key')

    def _add_honorific(self, df):
        df['Honorific'] = df['Name'].str.extract(r',\s*([^\.]+)\.')
        return df

    def _extract_cabin(self, df):
        df[['Cabin_level', 'Cabin_number']] = df['Cabin'].str.extract(r'([A-Za-z]+)(\d+)')
        return df

    def _add_family_size(self, df):
        df['Family_size'] = df[['SibSp', 'Parch']].sum(axis=1)
        return df

    def _drop_features(self, df):
        df = df.drop(columns=self.config['drop_features'])
        return df

    def transform(self, df):
        df = self._add_honorific(df)
        df = self._extract_cabin(df)
        df = self._add_family_size(df)
        df = self._drop_features(df)
        return df
