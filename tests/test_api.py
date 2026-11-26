from fastapi.testclient import TestClient
from finqa_workbench.api import app

def test_aon_calculation():
    response = TestClient(app).post("/qa", json={
        "sample": 6,
        "calculation": {"operation": "percent_change", "cells": ["table_5:1", "table_5:2"], "unit_source": "text_8"},
    })
    assert response.status_code == 200
    result = response.json()["calculation"]
    assert round(float(result["result"]), 2) == 5.74
    assert result["operands"][0]["source_anchor"] == "s6-table_5"
