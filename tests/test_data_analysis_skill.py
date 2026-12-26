from app.skills.data_analysis import DataAnalysisSkill


def test_summary_statistics():
    result = DataAnalysisSkill().run({"numbers": [100, 120, 90, 150]})
    assert result["count"] == 4
    assert result["sum"] == 460.0
    assert result["mean"] == 115.0
    assert result["median"] == 110.0
    assert result["min"] == 90.0
    assert result["max"] == 150.0
    assert result["stdev"] > 0


def test_single_operations():
    skill = DataAnalysisSkill()
    assert skill.run({"numbers": [1, 2, 3], "operation": "mean"})["mean"] == 2.0
    assert skill.run({"numbers": [1, 2, 3], "operation": "sum"})["sum"] == 6.0
    assert skill.run({"numbers": [5], "operation": "stdev"})["stdev"] == 0.0


def test_growth_rate():
    result = DataAnalysisSkill().run(
        {"numbers": [100, 150], "operation": "growth_rate"}
    )
    assert result["growth_rate"] == 0.5


def test_invalid_inputs_are_errors_not_exceptions():
    skill = DataAnalysisSkill()
    assert skill.run({"numbers": []}).startswith("Error")
    assert skill.run({"numbers": ["a"]}).startswith("Error")
    assert skill.run({"numbers": [True, 1]}).startswith("Error")
    assert skill.run({"numbers": [1], "operation": "growth_rate"}).startswith("Error")
    assert skill.run({"numbers": [1, 2], "operation": "nope"}).startswith("Error")
