import pytest

from components.register_model import champion_choosing, compare_with_production

class TestChampionChoosing:
    def test_metrics_missing(self):
        with pytest.raises(ValueError):
            champion_choosing({'model': {}})

    def test_auc_missing(self):
        with pytest.raises(ValueError):
            champion_choosing({'model': {'metrics': {}}})

    def test_champion_choosing(self):
        models = {
            'model1': {'metrics': {'auc': 0.8}},
            'model2': {'metrics': {'auc': 0.9}}
        }
        assert champion_choosing(models) == {'name': 'model2', 'auc': 0.9}

class TestCompareWithProduction:
    def test_metrics_missing(self):
        with pytest.raises(ValueError):
            compare_with_production({}, {'metrics': {'auc': 0.9}}, 0.1)

    def test_auc_missing(self):
        with pytest.raises(ValueError):
            compare_with_production({'metrics': {'auc': 0.8}}, {'metrics': {}}, 0.1)

    def test_compare_with_production_promote(self):
        prod_model = {'metrics': {'auc': 0.8}}
        candidate_model = {'metrics': {'auc': 0.9}}
        result = compare_with_production(prod_model, candidate_model, 0.05)
        assert result['promote'] is True
        assert result['candidate_auc'] == 0.9
        assert result['production_auc'] == 0.8
        assert result['improvement'] == pytest.approx(0.1)

    def test_compare_with_production_not_promote(self):
        prod_model = {'metrics': {'auc': 0.8}}
        candidate_model = {'metrics': {'auc': 0.7}}
        result = compare_with_production(prod_model, candidate_model, 0.1)
        assert result['promote'] is False
        assert result['candidate_auc'] == 0.7
        assert result['production_auc'] == 0.8
        assert result['improvement'] == pytest.approx(-0.1)

    def test_compare_with_production_threshold(self):
        prod_model = {'metrics': {'auc': 0.8}}
        candidate_model = {'metrics': {'auc': 0.85}}
        result = compare_with_production(prod_model, candidate_model, 0.1)
        assert result['promote'] is False
        assert result['candidate_auc'] == 0.85
        assert result['production_auc'] == 0.8
        assert result['improvement'] == pytest.approx(0.05)
        